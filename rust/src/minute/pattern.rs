//! First qualifying intraday pullback per asset. The caller supplies the strategy
//! thresholds, eligibility mask and exchange limit prices.
use super::SLOTS;
use crate::row_major;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

#[derive(FromPyObject)]
pub(super) struct PullbackRule {
    max_prior_return: f64,
    room_factor: f64,
    min_price_factor: f64,
    min_body_factor: f64,
    min_peak_factor: f64,
    peak_ceiling: f64,
    low_ceiling: f64,
    rebound_factor: f64,
    flush_ceiling: f64,
    flush_rebound: f64,
    lookback: usize,
    max_age: usize,
    last_minute: usize,
    first_minute: usize,
    afternoon_first: usize,
    touch_tolerance: f64,
}

type Candidate = (usize, usize, usize, usize);

#[pyfunction]
pub(super) fn first_pullbacks(
    bars: Vec<PyReadonlyArray2<'_, f64>>,
    reference: PyReadonlyArray1<'_, f64>,
    prior: PyReadonlyArray1<'_, f64>,
    limits: PyReadonlyArray1<'_, f64>,
    known: PyReadonlyArray2<'_, u8>,
    target: PyReadonlyArray1<'_, u8>,
    rule: PullbackRule,
) -> PyResult<Vec<Candidate>> {
    let n = reference.len();
    if bars.len() != 5
        || prior.len() != n
        || limits.len() != n
        || target.len() != n
        || rule.lookback == 0
        || rule.last_minute >= SLOTS
        || rule.first_minute < 2
        || rule.afternoon_first < 122
        || rule.afternoon_first > SLOTS
        || !rule.touch_tolerance.is_finite()
        || rule.touch_tolerance < 0.0
    {
        return Err(PyValueError::new_err("invalid pullback parameters or axes"));
    }
    let shape = [n, SLOTS];
    let fields = bars
        .iter()
        .map(|a| row_major(a, &shape))
        .collect::<PyResult<Vec<_>>>()?;
    let mask = row_major(&known, &shape)?;
    let eligible = target.as_slice()?;
    let reference = reference.as_slice()?;
    let prior = prior.as_slice()?;
    let upper = limits.as_slice()?;
    let mut found = Vec::new();
    for i in 0..n {
        if eligible[i] == 0 || prior[i].is_nan() || prior[i] > rule.max_prior_return + 1e-10 {
            continue;
        }
        let row = |j: usize| &fields[j][i * SLOTS..(i + 1) * SLOTS];
        let (open, high, low, close, volume) = (row(0), row(1), row(2), row(3), row(4));
        for t in 0..=rule.last_minute {
            // A missing high poisons maximum.accumulate, just like a prior touch.
            let threshold = upper[i] - rule.touch_tolerance;
            if high[t].is_nan() || threshold.is_nan() || high[t] >= threshold {
                break;
            }
            if t < rule.first_minute
                || (120..rule.afternoon_first).contains(&t)
                || mask[i * SLOTS + t] == 0
            {
                continue;
            }
            let price = close[t];
            let prev = close[t - 1];
            if !(price * rule.room_factor <= upper[i] + 1e-9
                && price >= rule.min_price_factor * reference[i] - 1e-9
                && price >= rule.min_body_factor * open[t] - 1e-9
                && 2.0 * price >= high[t] + low[t] - 1e-9
                && price > prev + 1e-8)
            {
                continue;
            }
            let start = t
                .saturating_sub(rule.lookback)
                .max(if t > 120 { 121 } else { 1 });
            if !volume[start..t].iter().all(|&v| v > 0.0) {
                continue;
            }
            // Equal extremes resolve to the most recent bar, including a same-bar rebound.
            let mut peak = start;
            for j in start + 1..t {
                if high[j] >= high[peak] {
                    peak = j;
                }
            }
            let mut trough = peak + 1;
            for j in peak + 2..=t {
                if low[j].is_nan() || low[j] <= low[trough] {
                    trough = j;
                }
            }
            let (top, bottom) = (high[peak], low[trough]);
            if top < rule.min_peak_factor * reference[i] - 1e-9
                || price > rule.peak_ceiling * top + 1e-9
                || bottom > rule.low_ceiling * top + 1e-9
                || price < rule.rebound_factor * bottom - 1e-9
                || t - trough > rule.max_age
            {
                continue;
            }
            if trough == t
                && (bottom > rule.flush_ceiling * prev + 1e-9
                    || price < rule.flush_rebound * bottom - 1e-9
                    || 2.0 * price < prev + bottom - 1e-9)
            {
                continue;
            }
            found.push((t, i, peak, trough));
            break;
        }
    }
    found.sort_unstable();
    Ok(found)
}

#[derive(FromPyObject)]
pub(super) struct SessionRules {
    min_scale: f64,
    max_scale: f64,
    bar_tolerance: f64,
    limit_tolerance: f64,
    touch_tolerance: f64,
}

// The matrices belong to this invocation. Project OHLC in place, then make
// validity cumulative so a gap never retroactively creates an earlier signal.
type SessionState<'py> = (
    Bound<'py, numpy::PyArray1<f64>>,
    Bound<'py, numpy::PyArray2<bool>>,
    Bound<'py, numpy::PyArray2<bool>>,
    Bound<'py, numpy::PyArray1<i64>>,
);
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_session<'py>(
    py: Python<'py>,
    mut prices: Vec<numpy::PyReadwriteArray2<'py, f64>>,
    volume: PyReadonlyArray2<'py, f64>,
    opening: PyReadonlyArray1<'py, f64>,
    upper: PyReadonlyArray1<'py, f64>,
    lower: PyReadonlyArray1<'py, f64>,
    median: PyReadonlyArray2<'py, f64>,
    rule: SessionRules,
) -> PyResult<SessionState<'py>> {
    use numpy::{IntoPyArray, ndarray::Array2};
    let n = opening.len();
    let shape = [n, SLOTS];
    if upper.len() != n
        || lower.len() != n
        || prices
            .iter()
            .any(|a| a.shape() != shape || !a.is_c_contiguous())
    {
        return Err(PyValueError::new_err("inconsistent session axes"));
    }
    if !(rule.min_scale.is_finite()
        && rule.min_scale > 0.0
        && rule.max_scale.is_finite()
        && rule.max_scale >= rule.min_scale
        && [
            rule.bar_tolerance,
            rule.limit_tolerance,
            rule.touch_tolerance,
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0))
    {
        return Err(PyValueError::new_err("invalid session tolerances"));
    }
    let [op, hi, lo, close] = prices.as_mut_slice() else {
        return Err(PyValueError::new_err("expected OHLC"));
    };
    let (op, hi, lo, close) = (
        op.as_slice_mut()?,
        hi.as_slice_mut()?,
        lo.as_slice_mut()?,
        close.as_slice_mut()?,
    );
    let (opening, upper, lower) = (opening.as_slice()?, upper.as_slice()?, lower.as_slice()?);
    let (vol, median) = (row_major(&volume, &shape)?, row_major(&median, &shape)?);
    let mut scales = vec![0.0; n];
    let mut first = vec![999i64; n];
    let mut valid = Array2::from_elem((n, SLOTS), false);
    let mut known = Array2::from_elem((n, SLOTS), false);
    for i in 0..n {
        let start = i * SLOTS;
        let ratio = if op[start] > 0.0 {
            opening[i] / op[start]
        } else {
            0.0
        };
        scales[i] = ratio;
        let mut complete = (rule.min_scale..=rule.max_scale).contains(&ratio) && vol[start] > 0.0;
        for t in 0..SLOTS {
            let j = start + t;
            op[j] *= ratio;
            hi[j] *= ratio;
            lo[j] *= ratio;
            close[j] *= ratio;
            complete = complete
                && !op[j].is_nan()
                && !close[j].is_nan()
                && hi[j] >= op[j].max(close[j]) - rule.bar_tolerance
                && lo[j] <= op[j].min(close[j]) + rule.bar_tolerance
                && lo[j] > 0.0
                && hi[j] <= upper[i] + rule.limit_tolerance
                && lo[j] >= lower[i] - rule.limit_tolerance
                && vol[j] >= 0.0
                && vol[j].is_finite();
            valid[(i, t)] = complete;
            if complete && vol[j] > 0.0 {
                known[(i, t)] = median[j] > 0.0;
                if first[i] == 999 && hi[j] >= upper[i] - rule.touch_tolerance {
                    first[i] = t as i64;
                }
            }
        }
    }
    Ok((
        scales.into_pyarray(py),
        valid.into_pyarray(py),
        known.into_pyarray(py),
        first.into_pyarray(py),
    ))
}
