use crate::execution_error::{ExecutionError, Result};

pub(crate) fn bar_flags(prices: [f32; 4], volume: f32) -> (bool, bool) {
    let present = prices.iter().any(|price| price.is_finite());
    let valid = present && prices.iter().any(|price| *price > 0.0);
    let maximum = prices.into_iter().fold(f32::NAN, f32::max);
    let minimum = prices.into_iter().fold(f32::NAN, f32::min);
    let relative_tolerance = prices[3].abs() * 1e-4_f32;
    let tolerance = if relative_tolerance.is_nan() {
        f32::NAN
    } else {
        relative_tolerance.max(0.01_f32)
    };
    (
        present,
        valid && !((volume <= 0.0 || volume.is_nan()) && maximum - minimum <= tolerance),
    )
}

pub(crate) struct ShiftedSignals {
    pub(crate) flags: Vec<u8>,
    pub(crate) source: Vec<i32>,
    pub(crate) codes: Vec<i16>,
}

pub(crate) fn shift_signals(
    raw: &[u8],
    codes: Option<&[i16]>,
    present: &[u8],
    days: usize,
    assets: usize,
    delay: usize,
) -> Result<ShiftedSignals> {
    let cells = days
        .checked_mul(assets)
        .ok_or(ExecutionError::Input("market matrix dimensions overflow"))?;
    if delay > 1 || days > i32::MAX as usize {
        return Err(ExecutionError::Input(
            "unsupported signal offset or date axis",
        ));
    }
    if raw.len() != cells || present.len() != cells || codes.is_some_and(|col| col.len() != cells) {
        return Err(ExecutionError::Input(
            "signal matrix columns do not match the market",
        ));
    }
    let mut shifted = ShiftedSignals {
        flags: vec![0; cells],
        source: vec![-1; cells],
        codes: vec![-1; cells],
    };
    let mut previous = vec![None; assets];
    for day in 0..days {
        let row = day * assets;
        for (asset, previous_cell) in previous.iter_mut().enumerate() {
            let target = row + asset;
            if present[target] == 0 {
                continue;
            }
            let source = if delay == 0 {
                Some(target)
            } else {
                *previous_cell
            };
            *previous_cell = Some(target);
            if let Some(source) = source.filter(|source| raw[*source] != 0) {
                shifted.flags[target] = 1;
                shifted.source[target] = (source / assets) as i32;
                shifted.codes[target] = codes.map_or(-1, |values| values[source]);
            }
        }
    }
    Ok(shifted)
}

#[cfg(feature = "python")]
pub(crate) mod python {
    use super::{bar_flags, shift_signals};
    use crate::row_major;
    use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
    use pyo3::prelude::*;

    type ShiftResult<'py> = (
        Bound<'py, PyArray2<u8>>,
        Bound<'py, PyArray2<i32>>,
        Bound<'py, PyArray2<i16>>,
    );

    #[pyfunction]
    pub(crate) fn delay_signals<'py>(
        py: Python<'py>,
        raw: PyReadonlyArray2<'py, u8>,
        codes: PyReadonlyArray2<'py, i16>,
        present: PyReadonlyArray2<'py, u8>,
        delay: usize,
    ) -> PyResult<ShiftResult<'py>> {
        let shape = raw.shape();
        let shifted = shift_signals(
            row_major(&raw, shape)?,
            Some(row_major(&codes, shape)?),
            row_major(&present, shape)?,
            shape[0],
            shape[1],
            delay,
        )?;
        let shape = [shape[0], shape[1]];
        Ok((
            shifted.flags.into_pyarray(py).reshape(shape)?,
            shifted.source.into_pyarray(py).reshape(shape)?,
            shifted.codes.into_pyarray(py).reshape(shape)?,
        ))
    }

    #[pyfunction]
    pub(crate) fn tradable_bars<'py>(
        py: Python<'py>,
        open: PyReadonlyArray2<'py, f32>,
        high: PyReadonlyArray2<'py, f32>,
        low: PyReadonlyArray2<'py, f32>,
        close: PyReadonlyArray2<'py, f32>,
        volume: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let shape = open.shape();
        let [open, high, low, close, volume] = [
            row_major(&open, shape)?,
            row_major(&high, shape)?,
            row_major(&low, shape)?,
            row_major(&close, shape)?,
            row_major(&volume, shape)?,
        ];
        let tradable: Vec<_> = (0..open.len())
            .map(|idx| {
                u8::from(bar_flags([open[idx], high[idx], low[idx], close[idx]], volume[idx]).1)
            })
            .collect();
        tradable.into_pyarray(py).reshape([shape[0], shape[1]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_uses_the_next_present_bar_of_the_same_asset() {
        let present = [1, 1, 0, 1, 1, 0, 1, 1];
        let active = [1, 1, 1, 1, 0, 1, 1, 1];
        let codes = [4, 5, 6, 7, 8, 9, 10, 11];
        let shifted = shift_signals(&active, Some(&codes), &present, 4, 2, 1).unwrap();
        assert_eq!(shifted.flags, [0, 0, 0, 1, 1, 0, 0, 1]);
        assert_eq!(shifted.source, [-1, -1, -1, 0, 0, -1, -1, 1]);
        assert_eq!(shifted.codes, [-1, -1, -1, 5, 4, -1, -1, 7]);
    }
}
