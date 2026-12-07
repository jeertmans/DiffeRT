use pyo3::{prelude::*, wrap_pymodule};

pub mod geometry;

/// Core of DiffeRT module, implemented in Rust.
#[cfg(not(tarpaulin_include))]
#[pymodule(gil_used = false)]
fn _differt_core(m: Bound<'_, PyModule>) -> PyResult<()> {
    pyo3_log::init();

    let mut version = env!("CARGO_PKG_VERSION").to_string();
    version = version
        .replace("-alpha.", "a")
        .replace("-alpha", "a0")
        .replace("-beta.", "b")
        .replace("-beta", "b0")
        .replace("-rc.", "rc")
        .replace("-rc", "rc0");
    m.add("__version__", version)?;
    let version_info = (
        env!("CARGO_PKG_VERSION_MAJOR").parse::<u32>().unwrap(),
        env!("CARGO_PKG_VERSION_MINOR").parse::<u32>().unwrap(),
        env!("CARGO_PKG_VERSION_PATCH").parse::<u32>().unwrap(),
    );
    m.add("__version_info__", version_info)?;
    m.add_wrapped(wrap_pymodule!(geometry::geometry))?;
    Ok(())
}
