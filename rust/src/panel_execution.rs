//! Numeric execution helpers for the original long-panel and minute APIs.

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;

use crate::matrix_execution::{numpy_sum, valid_price};

#[pyfunction]
#[pyo3(signature = (rows, reference, kind))]
pub(crate) fn minute_price(
    rows: PyReadonlyArray2<'_, f64>,
    reference: Option<f64>,
    kind: &str,
) -> PyResult<Option<f64>> {
    let [length, columns] = [rows.shape()[0], rows.shape()[1]];
    if length == 0 || (kind == "trigger" && (length < 2 || columns < 4)) {
        return Ok(None);
    }
    if columns == 0 || !matches!(kind, "buy" | "sell" | "trigger") {
        return Err(PyValueError::new_err("invalid minute price input"));
    }
    let rows = rows.as_array();
    let valid_reference = reference.filter(|price| valid_price(*price));
    if kind == "trigger" {
        let Some(reference) = valid_reference else {
            return Ok(None);
        };
        let mut previous_above = true;
        for row in 0..length {
            let close = rows[[row, 3]];
            if previous_above && close.is_finite() && close < reference {
                return Ok((row + 1 < length)
                    .then(|| rows[[row + 1, 0]])
                    .filter(|price| valid_price(*price)));
            }
            previous_above = close.is_finite() && close >= reference;
        }
        return Ok(None);
    }

    let close = rows[[length - 1, if columns > 3 { 3 } else { 0 }]];
    if let Some(reference) = valid_reference {
        let sell = kind == "sell";
        let crosses = |price: f64| {
            price.is_finite()
                && if sell {
                    price <= reference
                } else {
                    price >= reference
                }
        };
        if crosses(rows[[0, 0]]) {
            return Ok(Some(rows[[0, 0]]));
        }
        let column = if sell { 2 } else { 1 };
        let column = if columns > column { column } else { 0 };
        if rows.column(column).iter().any(|&price| crosses(price)) {
            return Ok(Some(reference));
        }
    } else if columns > 5 {
        let column = |index| {
            rows.column(index)
                .iter()
                .map(|&value| if value.is_nan() { 0.0 } else { value })
                .collect::<Vec<_>>()
        };
        let volume = numpy_sum(&column(4));
        let amount = numpy_sum(&column(5));
        if volume > 0.0 && amount > 0.0 {
            return Ok(Some(amount / (volume * 100.0)));
        }
    }
    Ok(close.is_finite().then_some(close))
}

type PanelTrade = (usize, usize, usize, f64, f64, f64, usize, &'static str);

#[pyfunction]
pub(crate) fn execute_simple_panel(
    quotes: (PyReadonlyArray1<'_, f64>, PyReadonlyArray1<'_, f64>),
    signal: (PyReadonlyArray1<'_, u8>, PyReadonlyArray1<'_, u8>),
    asset_ids: PyReadonlyArray1<'_, usize>,
    asset_count: usize,
    fills: (bool, bool, bool),
    config: (Option<f64>, Option<f64>, f64),
) -> PyResult<Vec<PanelTrade>> {
    let (open, close) = (quotes.0.as_array(), quotes.1.as_array());
    let (entry, exit) = (signal.0.as_array(), signal.1.as_array());
    let assets = asset_ids.as_array();
    let count = assets.len();
    if [entry.len(), exit.len(), open.len(), close.len()]
        .iter()
        .any(|&n| n != count)
    {
        return Err(PyValueError::new_err(
            "panel columns do not share a row count",
        ));
    }
    let (entry_shift, exit_open, entry_open) = fills;
    let (stop, max_hold, fees) = config;
    let mut grouped = vec![Vec::new(); asset_count];
    for (row, &asset) in assets.iter().enumerate() {
        grouped
            .get_mut(asset)
            .ok_or_else(|| PyValueError::new_err("invalid panel asset index"))?
            .push(row);
    }
    let mut trades = Vec::new();
    for (asset, rows) in grouped.into_iter().enumerate() {
        let mut position = None;
        for (offset, row) in rows.into_iter().enumerate() {
            let adjacent = row > 0 && assets[row - 1] == asset;
            if let Some((entry_row, entry_offset, entry_price)) = position {
                let duration = offset - entry_offset;
                if stop.is_some() && entry_price == 0.0 {
                    return Err(PyZeroDivisionError::new_err("float division by zero"));
                }
                let exit_price = if exit_open { open[row] } else { close[row] };
                let signal = if exit_open {
                    adjacent && exit[row - 1] != 0
                } else {
                    exit[row] != 0
                };
                let scheduled = if signal {
                    Some("signal")
                } else if max_hold.is_some_and(|max| duration as f64 >= max) {
                    Some("max_hold")
                } else {
                    None
                };
                let stop_reason = stop
                    .is_some_and(|loss| (exit_price - entry_price) / entry_price <= -loss.abs())
                    .then_some("stop_loss");
                let reason = if exit_open {
                    scheduled.or(stop_reason)
                } else {
                    stop_reason.or(scheduled)
                };
                let Some(reason) = reason else { continue };
                let pnl = if entry_price > 0.0 {
                    (exit_price - entry_price) / entry_price
                } else {
                    0.0
                };
                trades.push((
                    asset,
                    entry_row,
                    row,
                    entry_price,
                    exit_price,
                    pnl - fees,
                    duration,
                    reason,
                ));
                position = None;
            } else if if entry_shift {
                adjacent && entry[row - 1] != 0
            } else {
                entry[row] != 0
            } {
                position = Some((row, offset, if entry_open { open[row] } else { close[row] }));
            }
        }
    }
    Ok(trades)
}
