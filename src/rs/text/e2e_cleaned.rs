//! E2E NLG cleaned corpus (Dusek et al. 2019) as a
//! [`oa::data::Dataset`].
//!
//! The `{train-fixed.no-ol,devel-fixed.no-ol,test-fixed}.csv` members
//! materialize through [`ensure_pack`](crate::core::pack::ensure_pack)
//! under `e2e_cleaned/1.0.0`. Rows carry `mr` (meaning-representation
//! slot list), `ref` (cleaned reference text), `fixed` (row-was-fixed
//! flag), and `orig_mr` (pre-cleaning meaning representation). Rows
//! decode through `recordl` to `[N, K_i]` F32 byte matrices over
//! `mr`, `ref`, `orig_mr`, plus a `[N]` F32 `fixed` flag.
//! `get_item` returns the `[1, sum(K_i)]` end-to-end field row.

use std::path::Path;

use oa::data::{Dataset, Sample};
use oa::matrix::Matrix;
use oa::{Error, Result, Runtime};

use crate::core::decode::Decoded;
use crate::core::pack::FetchProgress;
use crate::text::recordl::{self, RecordData};

#[path = "e2e_cleaned.gen.rs"]
mod generated;

pub(crate) use generated::E2E_CLEANED_PACK;
pub use generated::{E2eCleanedConfig, E2eCleanedSplit};

const FIELDS: &[&str] = &["mr", "ref", "orig_mr"];
const FIXED_NAMES: &[&str] = &["0", "1"];

fn member(split: E2eCleanedSplit) -> &'static str {
	match split {
		E2eCleanedSplit::Train => "train-fixed.no-ol.csv",
		E2eCleanedSplit::Validation => "devel-fixed.no-ol.csv",
		E2eCleanedSplit::Test => "test-fixed.csv",
	}
}

fn decode_split(pack: &str, dir: &Path, split: E2eCleanedSplit) -> Result<(Decoded, Vec<String>)> {
	let name = member(split);
	let body =
		std::fs::read(dir.join(name)).map_err(|error| Error::io("read e2e_cleaned member", error))?;
	let rows = crate::core::csv::parse(pack, &body)?;
	let mut texts = Vec::with_capacity(rows.len() - 1);
	let mut labels = Vec::with_capacity(rows.len() - 1);
	for (row, record) in rows.iter().enumerate().skip(1) {
		if record.len() != 4 {
			return Err(Error::data_loss(format!(
				"{pack} {name} row {row} has {} fields, expected 4",
				record.len()
			)));
		}
		if record[2] != "0" && record[2] != "1" {
			return Err(Error::data_loss(format!(
				"{pack} {name} row {row} fixed flag '{}' is not 0/1",
				record[2]
			)));
		}
		texts.push(vec![
			record[0].clone(),
			record[1].clone(),
			record[3].clone(),
		]);
		labels.push(record[2].clone());
	}
	recordl::decode_rows(
		pack,
		FIELDS,
		FIXED_NAMES,
		FIXED_NAMES,
		true,
		&texts,
		&labels,
		"csv",
	)
}

/// E2E NLG cleaned corpus over 3 text fields + `fixed` flags.
pub struct E2eCleaned {
	data: RecordData,
	split: E2eCleanedSplit,
}

impl E2eCleaned {
	/// Fetch, verify, and decode the selected split on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors and CSV parse errors.
	pub fn decode(config: &E2eCleanedConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &E2eCleanedConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => crate::core::pack::data_root()?,
		};
		let dir = crate::core::pack::ensure_pack_with_progress(&E2E_CLEANED_PACK, &root, progress)?;
		let (decoded, _) = decode_split("e2e_cleaned", &dir, config.split)?;
		Ok(decoded)
	}

	/// [`load_on`](Self::load_on) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`load_on`](Self::load_on), plus
	/// `Cancelled` when the callback aborts a fetch.
	pub fn load_with_progress_on(
		engine: &Runtime,
		config: &E2eCleanedConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		Ok(Self {
			data: RecordData::upload(
				engine,
				FIELDS,
				&decoded,
				FIXED_NAMES.iter().map(|name| (*name).to_owned()).collect(),
				true,
			)?,
			split: config.split,
		})
	}

	/// `[N, K]` F32 byte matrix for text field `field` (0-based, in
	/// the documented field order).
	///
	/// # Errors
	///
	/// Returns `invalid_argument` when `field` is out of range.
	pub fn field(&self, field: usize) -> Result<&Matrix> {
		self
			.data
			.fields
			.get(field)
			.ok_or_else(|| oa::Error::invalid_argument("e2e_cleaned field index out of range"))
	}

	/// `[N, K]` F32 `mr` meaning-representation field, zero-padded.
	///
	/// # Errors
	///
	/// Returns `invalid_argument` when the field index is out of range.
	pub fn mr(&self) -> Result<&Matrix> {
		self.field(0)
	}

	/// `[N, K]` F32 `ref` cleaned-reference field, zero-padded.
	///
	/// # Errors
	///
	/// Returns `invalid_argument` when the field index is out of range.
	pub fn reference(&self) -> Result<&Matrix> {
		self.field(1)
	}

	/// `[N]` F32 `fixed` flag matrix (1 = row was cleaned).
	#[must_use]
	pub const fn fixed(&self) -> Option<&Matrix> {
		self.data.labels.as_ref()
	}

	/// The selected split.
	#[must_use]
	pub const fn split(&self) -> E2eCleanedSplit {
		self.split
	}
}

impl Dataset for E2eCleaned {
	fn len(&self) -> i64 {
		i64::try_from(self.data.rows()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.data.item(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		self.data.sample(index)
	}
}
