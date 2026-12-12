use crate::row_major;
use numpy::{
    IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray::Array2,
};
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyfunction]
pub(super) fn volume_median5<'py>(
    py: Python<'py>,
    days: Vec<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if days.len() != 5 {
        return Err(PyValueError::new_err("expected exactly five sessions"));
    }
    let shape = days[0].shape();
    let data = days
        .iter()
        .map(|a| row_major(a, shape))
        .collect::<PyResult<Vec<_>>>()?;
    let mut result = Array2::zeros((shape[0], shape[1]));
    for (i, value) in result.iter_mut().enumerate() {
        let (a, b, c, d, e) = (data[0][i], data[1][i], data[2][i], data[3][i], data[4][i]);
        // The two middle values of the first four delimit the median of five.
        // Like np.median, one missing observation makes the entire cell missing.
        let lo = a.min(b).max(c.min(d));
        let hi = a.max(b).min(c.max(d));
        *value = if a.is_nan() || b.is_nan() || c.is_nan() || d.is_nan() || e.is_nan() {
            f64::NAN
        } else {
            lo.min(hi).max(e.min(lo.max(hi))) + 0.0
        };
    }
    Ok(result.into_pyarray(py))
}

// A final single-asset chunk is reduced along its fastest axis. Reproduce
// the eight-lane pairwise reduction used by the existing float32 windows.
fn pairwise(data: &[f32], count: usize, stride: usize) -> f32 {
    if count > 128 {
        let split = (count / 2) / 8 * 8;
        return pairwise(data, split, stride)
            + pairwise(&data[split * stride..], count - split, stride);
    }
    if count < 8 {
        return (0..count).fold(0.0, |sum, j| sum + data[j * stride]);
    }
    let mut lanes = [0.0; 8];
    for j in 0..count / 8 * 8 {
        lanes[j % 8] += data[j * stride];
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let mut sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
    for j in count / 8 * 8..count {
        sum += data[j * stride];
    }
    sum
}

// NumPy accumulates strided float32 windows in row order. Do not use rolling
// addition/subtraction or cumulative sums: both change the rounding history.
#[pyfunction]
pub(super) fn rolling_mean<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f32>,
    window: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if window == 0 {
        return Err(PyValueError::new_err("rolling window must be positive"));
    }
    let shape = values.shape();
    let (n, m) = (shape[0], shape[1]);
    let data = row_major(&values, shape)?;
    let mut result = Array2::from_elem((n, m), f32::NAN);
    if window <= n && m != 0 {
        for end in window..=n {
            let mut row = result.row_mut(end - 1);
            row.fill(0.0);
            for segment in data[(end - window) * m..end * m].chunks_exact(m) {
                for (y, x) in row.iter_mut().zip(segment) {
                    *y += *x;
                }
            }
            if window >= 8 && m % 256 == 1 {
                row[m - 1] = pairwise(&data[(end - window) * m + m - 1..], window, m);
            }
            for y in &mut row {
                *y /= window as f32;
            }
        }
    }
    Ok(result.into_pyarray(py))
}

// The effective-bar index may describe more observations than the field mask.
// Filter it before reducing, and sum in f64 in the same order as the existing kernel.
#[pyfunction]
pub(super) fn valid_mean<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f32>,
    valid: PyReadonlyArray2<'py, u8>,
    offsets: PyReadonlyArray1<'py, i64>,
    rows: PyReadonlyArray1<'py, i32>,
    window: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = values.shape();
    let (n, m) = (shape[0], shape[1]);
    let src = row_major(&values, shape)?;
    let mask = row_major(&valid, shape)?;
    let offsets = offsets.as_slice()?;
    let rows = rows.as_slice()?;
    if window == 0 || offsets.len() != m + 1 || offsets[0] != 0 || offsets[m] != rows.len() as i64 {
        return Err(PyValueError::new_err("invalid valid-bar index or window"));
    }
    let mut result = Array2::from_elem((n, m), f32::NAN);
    let mut ring = vec![0.0; window.min(n)];
    for col in 0..m {
        let observations = rows
            .get(offsets[col] as usize..offsets[col + 1] as usize)
            .ok_or_else(|| PyValueError::new_err("invalid valid-bar offsets"))?;
        if observations.len() < window {
            continue;
        }
        if observations.len() > n {
            return Err(PyValueError::new_err("invalid valid-bar count"));
        }
        let mut seen = 0;
        for &row in observations {
            let r = row as usize;
            if r >= n {
                return Err(PyValueError::new_err("invalid valid-bar row"));
            }
            let pos = r * m + col;
            if mask[pos] == 0 || !src[pos].is_finite() {
                continue;
            }
            ring[seen % window] = f64::from(src[pos]);
            seen += 1;
            if seen >= window {
                let (head, tail) = ring.split_at(seen % window);
                let total = tail.iter().chain(head).fold(0.0, |acc, x| acc + x);
                result[(r, col)] = (total / window as f64) as f32;
            }
        }
    }
    Ok(result.into_pyarray(py))
}
