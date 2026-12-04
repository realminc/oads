//! MathQA math word problems (AQUA-RAT, Amini et al. 2019) as a
//! [`oa::data::Dataset`].
//!
//! `MathQA.zip` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `math_qa/1.0.0`. The selected split reads its `{train,dev,test}.json`
//! member — a JSON array of `{Problem, Rationale, options, correct,
//! annotated_formula, linear_formula, category}` records — through
//! `recordl` to `[N, K_i]` F32 byte matrices over `problem`,
//! `rationale`, `options`, `annotated_formula`, `linear_formula`,
//! `category`, plus a `[N]` F32 label — the `correct` option letter
//! `a`..=`e` mapped to 0..=4. `get_item` returns the
//! `[1, sum(K_i)]` end-to-end field row.

use std::path::Path;

use oa::data::{Dataset, Sample};
use oa::matrix::Matrix;
use oa::{Error, Result, Runtime};

use crate::core::decode::Decoded;
use crate::core::pack::FetchProgress;
use crate::core::{extract, jsonl};
use crate::text::recordl::{self, RecordData};

#[path = "math_qa.gen.rs"]
mod generated;

pub(crate) use generated::MATH_QA_PACK;
pub use generated::{MathQaConfig, MathQaSplit};

const FIELDS: &[&str] = &[
	"problem",
	"rationale",
	"options",
	"annotated_formula",
	"linear_formula",
	"category",
];

const CLASSES: &[&str] = &["a", "b", "c", "d", "e"];

fn member(split: MathQaSplit) -> &'static str {
	match split {
		MathQaSplit::Train => "train.json",
		MathQaSplit::Validation => "dev.json",
		MathQaSplit::Test => "test.json",
	}
}

fn decode_split(pack: &str, zip_path: &Path, split: MathQaSplit) -> Result<(Decoded, Vec<String>)> {
	let name = member(split);
	let mut body: Option<Vec<u8>> = None;
	extract::walk_zip_file(
		zip_path,
		|entry| entry == name,
		|_, data| {
			body = Some(data.to_vec());
			Ok(())
		},
	)?;
	let body = body.ok_or_else(|| Error::data_loss(format!("{pack} archive lacks member {name}")))?;
	let objects: Vec<serde_json::Value> = serde_json::from_slice(&body)
		.map_err(|error| Error::data_loss(format!("{pack} {name} is not a JSON array: {error}")))?;

	let mut rows = Vec::with_capacity(objects.len());
	let mut labels = Vec::with_capacity(objects.len());
	for (row, object) in objects.iter().enumerate() {
		rows.push(vec![
			jsonl::scalar_at(pack, object, "Problem", row)?,
			jsonl::scalar_at(pack, object, "Rationale", row)?,
			jsonl::scalar_at(pack, object, "options", row)?,
			jsonl::scalar_at(pack, object, "annotated_formula", row)?,
			jsonl::scalar_at(pack, object, "linear_formula", row)?,
			jsonl::scalar_at(pack, object, "category", row)?,
		]);
		let correct = jsonl::scalar_at(pack, object, "correct", row)?;
		let correct = correct.trim();
		if !CLASSES.contains(&correct) {
			return Err(Error::data_loss(format!(
				"{pack} {name} row {row} correct '{correct}' is not a..e"
			)));
		}
		labels.push(correct.to_owned());
	}
	recordl::decode_rows(pack, FIELDS, CLASSES, CLASSES, true, &rows, &labels, "json")
}

/// MathQA problem dataset over 6 text fields + `a`..=`e` labels.
pub struct MathQa {
	data: RecordData,
	split: MathQaSplit,
}

impl MathQa {
	/// Fetch, verify, and decode the selected split on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors and JSON decode errors.
	pub fn decode(config: &MathQaConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &MathQaConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => crate::core::pack::data_root()?,
		};
		let dir = crate::core::pack::ensure_pack_with_progress(&MATH_QA_PACK, &root, progress)?;
		let (decoded, _) = decode_split("math_qa", &dir.join("MathQA.zip"), config.split)?;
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
		config: &MathQaConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		Ok(Self {
			data: RecordData::upload(
				engine,
				FIELDS,
				&decoded,
				CLASSES.iter().map(|name| (*name).to_owned()).collect(),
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
			.ok_or_else(|| oa::Error::invalid_argument("math_qa field index out of range"))
	}

	/// `[N, K]` F32 `problem` field, zero-padded.
	///
	/// # Errors
	///
	/// Returns `invalid_argument` when the field index is out of range.
	pub fn problem(&self) -> Result<&Matrix> {
		self.field(0)
	}

	/// `[N, K]` F32 `options` field, zero-padded.
	///
	/// # Errors
	///
	/// Returns `invalid_argument` when the field index is out of range.
	pub fn options(&self) -> Result<&Matrix> {
		self.field(2)
	}

	/// `[N]` F32 label matrix — `correct` letter `a`..=`e` as 0..=4
	/// into [`CLASSES`].
	#[must_use]
	pub const fn labels(&self) -> Option<&Matrix> {
		self.data.labels.as_ref()
	}

	/// The selected split.
	#[must_use]
	pub const fn split(&self) -> MathQaSplit {
		self.split
	}
}

impl Dataset for MathQa {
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
