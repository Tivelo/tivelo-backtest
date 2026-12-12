//! Read only the requested fields from one session. The caller owns path selection,
//! listing-date exclusions and fallback handling for nonstandard schemas.
use super::{SLOTS, slot};
use arrow_array::{
    Array, Float64Array, LargeStringArray, RecordBatch, StringArray, StringViewArray,
    TimestampMicrosecondArray,
};
use numpy::{
    IntoPyArray, PyArray2, PyReadonlyArray1, PyReadwriteArray3, PyUntypedArrayMethods,
    ndarray::Array2,
};
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};
use pyo3::{
    exceptions::{PyIOError, PyValueError},
    prelude::*,
};
use std::{collections::HashMap, fs::File, path::PathBuf};

const DUPLICATE: &str = "分钟行情有重复记录";

fn read(path: PathBuf, mut consume: impl FnMut(&RecordBatch) -> PyResult<bool>) -> PyResult<bool> {
    let file = File::open(path)?;
    let source = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
    let mut projection = Vec::new();
    for name in ["symbol", "datetime", "volume"] {
        let Ok(col) = source.schema().index_of(name) else {
            return Ok(false);
        };
        projection.push(col);
    }
    let mask = ProjectionMask::roots(source.parquet_schema(), projection);
    let reader = source
        .with_projection(mask)
        .with_batch_size(65_536)
        .build()
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
    for batch in reader {
        let batch = batch.map_err(|e| PyIOError::new_err(e.to_string()))?;
        if batch.columns().iter().any(|c| c.null_count() != 0) || !consume(&batch)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn values<'a>(batch: &'a RecordBatch, name: &str) -> Option<&'a [f64]> {
    Some(
        batch
            .column_by_name(name)?
            .as_any()
            .downcast_ref::<Float64Array>()?
            .values(),
    )
}

fn rows(
    batch: &RecordBatch,
    mut handle: impl FnMut(usize, &str, i64) -> PyResult<bool>,
) -> PyResult<bool> {
    let Some(ts) = batch
        .column_by_name("datetime")
        .and_then(|c| c.as_any().downcast_ref::<TimestampMicrosecondArray>())
    else {
        return Ok(false);
    };
    if ts.timezone().is_some() {
        return Ok(false);
    }
    let Some(symbol) = batch.column_by_name("symbol") else {
        return Ok(false);
    };
    let codes = symbol.as_any();
    macro_rules! visit {
        ($array:expr) => {
            for (i, &t) in ts.values().iter().enumerate() {
                if !handle(i, $array.value(i), t)? {
                    return Ok(false);
                }
            }
        };
    }
    if let Some(a) = codes.downcast_ref::<LargeStringArray>() {
        visit!(a);
    } else if let Some(a) = codes.downcast_ref::<StringArray>() {
        visit!(a);
    } else if let Some(a) = codes.downcast_ref::<StringViewArray>() {
        visit!(a);
    } else {
        return Ok(false);
    }
    Ok(true)
}

#[pyclass(frozen, module = "tivelo_backtest._rust_match")]
pub(super) struct MinuteSlots {
    names: HashMap<Vec<u8>, usize>,
    count: usize,
}
#[pymethods]
impl MinuteSlots {
    #[new]
    fn new(names: Vec<String>) -> Self {
        Self {
            count: names.len(),
            names: names
                .into_iter()
                .enumerate()
                .map(|(i, n)| (n.into_bytes(), i))
                .collect(),
        }
    }

    // Arrow may hand us a slice of a larger UTF-8 array. Offsets are absolute
    // within that backing buffer, not relative to the first row of the slice.
    fn add(
        &self,
        bytes: PyReadonlyArray1<'_, u8>,
        offsets: PyReadonlyArray1<'_, i64>,
        times: PyReadonlyArray1<'_, i64>,
        columns: Vec<PyReadonlyArray1<'_, f64>>,
        mut output: PyReadwriteArray3<'_, f64>,
    ) -> PyResult<()> {
        let text = bytes.as_slice()?;
        let off = offsets.as_slice()?;
        let ts = times.as_slice()?;
        if off.len() != ts.len() + 1
            || columns.is_empty()
            || columns.iter().any(|c| c.len() != ts.len())
            || output.shape() != [columns.len(), self.count, SLOTS]
            || !output.is_c_contiguous()
        {
            return Err(PyValueError::new_err("inconsistent minute slot axes"));
        }
        let fields = columns
            .iter()
            .map(|c| c.as_slice())
            .collect::<Result<Vec<_>, _>>()?;
        let out = output.as_slice_mut()?;
        let stride = self.count * SLOTS;
        let mut last = None;
        let mut id = None;
        let mut targets = Vec::with_capacity(ts.len());
        for (j, &time) in ts.iter().enumerate() {
            let code = text
                .get((off[j] as usize)..(off[j + 1] as usize))
                .ok_or_else(|| PyValueError::new_err("invalid symbol offsets"))?;
            if Some(code) != last {
                id = self.names.get(code).copied();
                last = Some(code);
            }
            let (Some(i), Some(k)) = (id, slot(time)) else {
                continue;
            };
            let position = i * SLOTS + k;
            if out[position].is_finite() {
                return Err(PyValueError::new_err(DUPLICATE));
            }
            // Mark this batch first so even a NaN opening price cannot hide two rows.
            out[position] = 0.0;
            targets.push((j, position));
        }
        for (n, src) in fields.iter().enumerate() {
            let dest = &mut out[n * stride..(n + 1) * stride];
            for &(j, pos) in &targets {
                dest[pos] = src[j];
            }
        }
        Ok(())
    }
}

#[pyfunction]
pub(super) fn read_minute_volume<'py>(
    py: Python<'py>,
    path: PathBuf,
    names: &MinuteSlots,
) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
    let data = py.detach(|| -> PyResult<_> {
        let mut matrix = Array2::from_elem((names.count, SLOTS), f64::NAN);
        let ok = read(path, |batch| {
            let Some(volume) = values(batch, "volume") else {
                return Ok(false);
            };
            let mut last = String::new();
            let mut id = None;
            rows(batch, |j, code, ts| {
                if !volume[j].is_finite() {
                    return Ok(false);
                }
                if code != last || code.is_empty() {
                    id = names.names.get(code.as_bytes()).copied();
                    last.clear();
                    last.push_str(code);
                }
                if let (Some(i), Some(k)) = (id, slot(ts)) {
                    if matrix[(i, k)].is_finite() {
                        return Err(PyValueError::new_err(DUPLICATE));
                    }
                    matrix[(i, k)] = volume[j];
                }
                Ok(true)
            })
        })?;
        Ok(ok.then_some(matrix))
    })?;
    Ok(data.map(|v| v.into_pyarray(py)))
}
