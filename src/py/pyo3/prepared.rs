//! Python access to the shared prepared TFDS record reader.

use std::collections::BTreeMap;
use std::path::PathBuf;

use oads::prepared::{self, Feature};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::error::python_error;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
	module.add_class::<Dataset>()?;
	module.add_class::<Records>()?;
	module.add_function(wrap_pyfunction!(prepared_catalog, module)?)?;
	Ok(())
}

#[pyfunction]
fn prepared_catalog(py: Python<'_>) -> PyResult<Py<PyDict>> {
	let result = PyDict::new(py);
	for pack in prepared::catalog() {
		let fields = PyDict::new(py);
		fields.set_item("version", &pack.version)?;
		fields.set_item("splits", &pack.splits)?;
		result.set_item(&pack.name, fields)?;
	}
	Ok(result.unbind())
}

#[pyclass(name = "PreparedDataset", module = "oads._native", frozen)]
struct Dataset(prepared::PreparedDataset);

#[pymethods]
impl Dataset {
	/// Open a registered local export in root/<name>/<version>.
	#[staticmethod]
	fn open(py: Python<'_>, root: PathBuf, name: String) -> PyResult<Self> {
		py.detach(|| prepared::PreparedDataset::open(&root, &name))
			.map(Self)
			.map_err(python_error)
	}

	#[getter]
	fn name(&self) -> &str {
		&self.0.pack().name
	}

	#[getter]
	fn version(&self) -> &str {
		&self.0.pack().version
	}

	#[getter]
	fn splits(&self) -> &BTreeMap<String, u64> {
		&self.0.pack().splits
	}

	/// TFDS feature metadata as JSON, if supplied by the export.
	#[getter]
	fn feature_schema_json(&self) -> Option<String> {
		self.0.feature_schema().map(ToString::to_string)
	}

	/// Stream the split in physical shard order with frame checksums.
	fn records(&self, split: &str) -> PyResult<Records> {
		self.0.records(split).map(Records).map_err(python_error)
	}
}

#[pyclass(name = "PreparedRecords", module = "oads._native")]
struct Records(prepared::Records);

#[pymethods]
impl Records {
	fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
		slf
	}

	fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
		let Some(record) = py
			.detach(|| self.0.next())
			.transpose()
			.map_err(python_error)?
		else {
			return Ok(None);
		};
		let result = PyDict::new(py);
		for (name, feature) in record {
			match feature {
				Feature::Bytes(values) => {
					let data = PyList::new(py, values.iter().map(|value| PyBytes::new(py, value)))?;
					result.set_item(name, data)?;
				}
				Feature::Float(values) => result.set_item(name, values)?,
				Feature::Int64(values) => result.set_item(name, values)?,
				Feature::Unset => result.set_item(name, py.None())?,
			}
		}
		Ok(Some(result.unbind()))
	}
}
