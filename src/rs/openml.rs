//! Downloadable OpenML tabular packs backed by verified dense ARFF files.
//!
//! The loader retains source column order, numeric precision, category
//! names, source target metadata, and missing values.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use oa::{Error, Result};
use serde::Serialize;

use crate::core::decode::Decoded;
use crate::core::pack::{self, FetchProgress, Pack, PackFile};

mod arff;
#[path = "openml/catalog.gen.rs"]
mod generated;

/// One registered dense ARFF dataset from OpenML.
pub struct OpenMlPack {
	/// Immutable OADS download manifest.
	pub manifest: Pack,
	/// OpenML dataset identifier, including its source revision.
	pub openml_id: u32,
	/// Display name from OpenML.
	pub title: &'static str,
	/// Public OpenML dataset page.
	pub source: &'static str,
	/// OpenML default target name or comma-separated names.
	pub target: Option<&'static str>,
	/// Row identifier column reported by OpenML, when present.
	pub row_id: Option<&'static str>,
	/// Comma-separated columns OpenML marks to ignore when training.
	pub ignore: Option<&'static str>,
	/// Number of source rows.
	pub rows: usize,
	/// Number of source columns, including the target.
	pub columns: usize,
}

/// One original ARFF column declaration.
#[derive(Debug, PartialEq, Serialize)]
pub struct Column {
	/// Source header name.
	pub name: String,
	/// Scalar or categorical field definition.
	pub kind: Kind,
}

/// The supported dense ARFF attribute kinds.
#[derive(Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
	/// Real or numeric, represented as F64.
	Numeric,
	/// Signed integer, represented as I64.
	Integer,
	/// Categorical values in the declaration's order.
	Nominal(Vec<String>),
	/// Arbitrary UTF-8 text.
	Text,
}

/// One field, retaining the source type and missingness.
#[derive(Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Cell {
	/// An unquoted ARFF question mark.
	Missing,
	/// A real value.
	Numeric(f64),
	/// An integer value.
	Integer(i64),
	/// A category or text field.
	Text(String),
}

/// The full tabular dataset in upstream row order.
#[derive(Debug, Serialize)]
pub struct Table {
	/// The ARFF relation name.
	pub relation: String,
	/// Field specifications in column order.
	pub columns: Vec<Column>,
	/// Records, with no imputation, normalization, or split applied.
	pub rows: Vec<Vec<Cell>>,
}

/// Registered packs in name order.
#[must_use]
pub const fn catalog() -> &'static [OpenMlPack] {
	generated::PACKS
}

pub(crate) fn find(name: &str) -> Option<&'static OpenMlPack> {
	let packs = catalog();
	packs
		.binary_search_by_key(&name, |pack| pack.manifest.name)
		.ok()
		.map(|index| &packs[index])
}

/// Fetch and decode a registered OpenML pack.
///
/// # Errors
///
/// Returns unknown-pack, cache, verification, or ARFF decode errors.
pub fn load(name: &str, cache_dir: Option<&Path>) -> Result<Table> {
	load_with_progress(name, cache_dir, &mut |_| true)
}

/// Fetch and decode a pack with progress notifications.
///
/// # Errors
///
/// Returns the errors of [`load`] and fetch cancellation.
pub fn load_with_progress(
	name: &str,
	cache_dir: Option<&Path>,
	progress: &mut impl FnMut(FetchProgress) -> bool,
) -> Result<Table> {
	let spec =
		find(name).ok_or_else(|| Error::invalid_argument(format!("unknown dataset pack '{name}'")))?;
	let root = match cache_dir {
		Some(root) => root.to_owned(),
		None => pack::data_root()?,
	};
	let directory = pack::ensure_pack_with_progress(&spec.manifest, &root, progress)?;
	let file = File::open(directory.join(spec.manifest.files[0].name))
		.map_err(|error| Error::io("open OpenML ARFF", error))?;
	arff::read(BufReader::new(file), spec.rows, spec.columns)
}

/// Encode the same host table for the existing foreign-language decode path.
pub(crate) fn decode(
	name: &str,
	cache_dir: Option<&Path>,
	progress: &mut impl FnMut(FetchProgress) -> bool,
) -> Result<Decoded> {
	let table = load_with_progress(name, cache_dir, progress)?;
	let text = serde_json::to_string(&table)
		.map_err(|error| Error::internal(format!("encode OpenML table: {error}")))?;
	Ok(Decoded {
		matrices: Vec::new(),
		text: Some(text),
		seq_len: 0,
	})
}
