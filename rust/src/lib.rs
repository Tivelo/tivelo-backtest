//! Native kernels for Tivelo backtesting.

mod execution_error;
#[cfg(feature = "python")]
mod ledger;
mod matrix_execution;
mod matrix_preparation;
#[cfg(feature = "python")]
mod minute;
#[cfg(feature = "python")]
mod panel_execution;
#[cfg(feature = "standalone")]
pub mod standalone;
#[cfg(feature = "python")]
mod strict_execution;

#[cfg(feature = "python")]
use numpy::{Element, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
fn matrix_array<'py, T: Element>(
    market: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<PyReadonlyArray2<'py, T>> {
    Ok(market.getattr(name)?.extract()?)
}

#[cfg(feature = "python")]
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

#[cfg(feature = "python")]
#[pymodule(gil_used = true)]
fn _rust_match(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(matrix_execution::execute_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(
        matrix_preparation::python::delay_signals,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        matrix_preparation::python::tradable_bars,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        panel_execution::execute_simple_panel,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(panel_execution::minute_price, module)?)?;
    minute::register(module)?;
    module.add_class::<ledger::Inventory>()?;
    module.add_function(wrap_pyfunction!(strict_execution::match_openings, module)?)?;
    module.add_function(wrap_pyfunction!(
        strict_execution::match_continuous_orders,
        module
    )?)
}
