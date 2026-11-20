use std::fmt;

#[derive(Debug)]
pub(crate) enum ExecutionError {
    Input(&'static str),
    SignalDate,
    ZeroDivision(&'static str),
    #[cfg(feature = "python")]
    Python(pyo3::PyErr),
}

pub(crate) type Result<T> = std::result::Result<T, ExecutionError>;

impl fmt::Display for ExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(message) | Self::ZeroDivision(message) => formatter.write_str(message),
            Self::SignalDate => formatter.write_str("signal date outside market matrix"),
            #[cfg(feature = "python")]
            Self::Python(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ExecutionError {}

#[cfg(feature = "python")]
impl From<pyo3::PyErr> for ExecutionError {
    fn from(error: pyo3::PyErr) -> Self {
        Self::Python(error)
    }
}

#[cfg(feature = "python")]
impl From<ExecutionError> for pyo3::PyErr {
    fn from(error: ExecutionError) -> Self {
        use pyo3::exceptions::{PyIndexError, PyValueError, PyZeroDivisionError};
        match error {
            ExecutionError::Input(message) => PyValueError::new_err(message),
            ExecutionError::SignalDate => {
                PyIndexError::new_err("signal date outside market matrix")
            }
            ExecutionError::ZeroDivision(message) => PyZeroDivisionError::new_err(message),
            ExecutionError::Python(error) => error,
        }
    }
}
