//! Definite Pronoun Resolution (Rahman & Ng, EMNLP 2012) as a
//! [`oa::data::Dataset`].
//!
//! `{train,test}.c.txt` are materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `definite_pronoun_resolution/1.1.0`. Each record spans four lines
//! plus a blank separator: sentence, target pronoun, comma-separated
//! candidate antecedents, correct antecedent. Rows decode through
//! `recordl` to `[N, K_i]` F32 byte matrices over `sentence`,
//! `pronoun`, `candidate0`, `candidate1`, plus a `[N]` F32 label —
//! the index (0/1) of the correct candidate. `get_item` returns the
//! `[1, sum(K_i)]` end-to-end field row.

use std::path::Path;

use oa::data::{Dataset, Sample};
use oa::matrix::Matrix;
use oa::{Error, Result, Runtime};

use crate::core::decode::Decoded;
use crate::core::pack::FetchProgress;
use crate::text::recordl::{self, RecordData};

#[path = "definite_pronoun_resolution.gen.rs"]
mod generated;

pub(crate) use generated::DEFINITE_PRONOUN_RESOLUTION_PACK;
pub use generated::{DefinitePronounResolutionConfig, DefinitePronounResolutionSplit};

const FIELDS: &[&str] = &["sentence", "pronoun", "candidate0", "candidate1"];

fn member(split: DefinitePronounResolutionSplit) -> &'static str {
	match split {
		DefinitePronounResolutionSplit::Train => "train.c.txt",
		DefinitePronounResolutionSplit::Test => "test.c.txt",
	}
}

fn decode_split(
	pack: &str,
	dir: &Path,
	split: DefinitePronounResolutionSplit,
) -> Result<(Decoded, Vec<String>)> {
	let text = std::fs::read_to_string(dir.join(member(split)))
		.map_err(|error| Error::io("read definite_pronoun_resolution member", error))?;
	let lines: Vec<&str> = text.lines().collect();
	let mut rows = Vec::new();
	let mut labels = Vec::new();
	for (block, chunk) in lines.chunks(5).enumerate() {
		if chunk.len() < 4 {
			if chunk.iter().all(|line| line.trim().is_empty()) {
				break;
			}
			return Err(Error::data_loss(format!(
				"{pack} record block {block} has {} lines, expected 4",
				chunk.len()
			)));
		}
		let (sentence, pronoun, candidates, correct) = (chunk[0], chunk[1], chunk[2], chunk[3]);
		let pair: Vec<&str> = candidates.split(',').map(str::trim).collect();
		if pair.len() != 2 {
			return Err(Error::data_loss(format!(
				"{pack} candidates '{candidates}' does not hold exactly two antecedents"
			)));
		}
		let correct = correct.trim();
		let label = pair
			.iter()
			.position(|candidate| candidate.eq_ignore_ascii_case(correct))
			.ok_or_else(|| {
				Error::data_loss(format!(
					"{pack} correct antecedent '{correct}' is not among '{candidates}'"
				))
			})?;
		rows.push(vec![
			sentence.to_owned(),
			pronoun.to_owned(),
			pair[0].to_owned(),
			pair[1].to_owned(),
		]);
		labels.push(label.to_string());
	}
	recordl::decode_rows(pack, FIELDS, &[], &["0", "1"], true, &rows, &labels, "txt")
}

/// Definite Pronoun Resolution dataset over 4 text fields.
pub struct DefinitePronounResolution {
	data: RecordData,
	split: DefinitePronounResolutionSplit,
}

impl DefinitePronounResolution {
	/// Fetch, verify, and decode the selected split on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors and record parse errors.
	pub fn decode(config: &DefinitePronounResolutionConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &DefinitePronounResolutionConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => crate::core::pack::data_root()?,
		};
		let dir = crate::core::pack::ensure_pack_with_progress(
			&DEFINITE_PRONOUN_RESOLUTION_PACK,
			&root,
			progress,
		)?;
		let (decoded, _) = decode_split("definite_pronoun_resolution", &dir, config.split)?;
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
		config: &DefinitePronounResolutionConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		Ok(Self {
			data: RecordData::upload(engine, FIELDS, &decoded, vec!["0".into(), "1".into()], true)?,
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
		self.data.fields.get(field).ok_or_else(|| {
			oa::Error::invalid_argument("definite_pronoun_resolution field index out of range")
		})
	}

	/// `[N, K]` F32 `sentence` field, zero-padded.
	///
	/// # Errors
	///
	/// Returns `invalid_argument` when the field index is out of range.
	pub fn sentence(&self) -> Result<&Matrix> {
		self.field(0)
	}

	/// `[N, K]` F32 `pronoun` field, zero-padded.
	///
	/// # Errors
	///
	/// Returns `invalid_argument` when the field index is out of range.
	pub fn pronoun(&self) -> Result<&Matrix> {
		self.field(1)
	}

	/// `[N]` F32 label matrix — index of the correct antecedent.
	#[must_use]
	pub const fn labels(&self) -> Option<&Matrix> {
		self.data.labels.as_ref()
	}

	/// The selected split.
	#[must_use]
	pub const fn split(&self) -> DefinitePronounResolutionSplit {
		self.split
	}
}

impl Dataset for DefinitePronounResolution {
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
