#[pyo3::pymodule]
mod wheel_smoke {
    use pyo3::buffer::PyBuffer;
    use pyo3::prelude::*;

    #[pyfunction]
    fn version() -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    /// Sum a flat float32 buffer: array.array('f'), numpy float32, memoryview.cast('f'),
    /// or raw little-endian bytes (len divisible by 4).
    #[pyfunction]
    fn sum_f32(py: Python<'_>, buf: &Bound<'_, PyAny>) -> PyResult<f64> {
        let values = match PyBuffer::<f32>::get(buf) {
            Ok(b) => b.to_vec(py)?,
            Err(_) => {
                let raw = PyBuffer::<u8>::get(buf)?.to_vec(py)?;
                if raw.len() % 4 != 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "byte buffer length not a multiple of 4",
                    ));
                }
                raw.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            }
        };
        Ok(values.iter().map(|&v| v as f64).sum())
    }
}
