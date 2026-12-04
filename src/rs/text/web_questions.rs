//! WebQuestions semantic-parsing QA as a [`oa::data::Dataset`].
//!
//! `webquestions.{train,test}` are CodaLab JSON-array members
//! materialized through [`ensure_pack`](crate::core::pack::ensure_pack)
//! under `web_questions/1.0.0`. Each record carries
//! `{url, targetValue, utterance}`; rows decode through `recordl` to
//! one `[N, K_i]` F32 byte matrix per field — `targetValue` is the
//! Freebase answer s-expression, not a class label, so the pack is
//! unlabeled. `get_item` returns the `[1, sum(K_i)]` end-to-end field
//! row in `utterance`, `targetValue`, `url` order.

use std::path::Path;

use oa::data::{Dataset, Sample};
use oa::matrix::Matrix;
use oa::{Error, Result, Runtime};

use crate::core::decode::Decoded;
use crate::core::pack::FetchProgress;
use crate::text::recordl::{self, RecordData};

#[path = "web_questions.gen.rs"]
mod generated;

pub(crate) use generated::WEB_QUESTIONS_PACK;
pub use generated::{WebQuestionsConfig, WebQuestionsSplit};

const FIELDS: &[&str] = &["utterance", "targetValue", "url"];

fn member(split: WebQuestionsSplit) -> &'static str {
	match split {
		WebQuestionsSplit::Train => "webquestions.train",
		WebQuestionsSplit::Test => "webquestions.test",
	}
}

fn decode_split(
	pack: &str,
	dir: &Path,
	split: WebQuestionsSplit,
) -> Result<(Decoded, Vec<String>)> {
	let body = std::fs::read(dir.join(member(split)))
		.map_err(|error| Error::io("read web_questions member", error))?;
	let objects: Vec<serde_json::Value> = serde_json::from_slice(&body)
		.map_err(|error| Error::data_loss(format!("{pack} member is not a JSON array: {error}")))?;
	let mut rows = Vec::with_capacity(objects.len());
	for (row, object) in objects.iter().enumerate() {
		rows.push(vec![
			crate::core::jsonl::scalar_at(pack, object, "utterance", row)?,
			crate::core::jsonl::scalar_at(pack, object, "targetValue", row)?,
			crate::core::jsonl::scalar_at(pack, object, "url", row)?,
		]);
	}
	recordl::decode_rows(pack, FIELDS, &[], &[], false, &rows, &[], "json")
}

/// WebQuestions QA dataset over 3 text fields.
pub struct WebQuestions {
	data: RecordData,
	split: WebQuestionsSplit,
}

impl WebQuestions {
	/// Fetch, verify, and decode the selected split on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors and JSON decode errors.
	pub fn decode(config: &WebQuestionsConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &WebQuestionsConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => crate::core::pack::data_root()?,
		};
		let dir = crate::core::pack::ensure_pack_with_progress(&WEB_QUESTIONS_PACK, &root, progress)?;
		let (decoded, _) = decode_split("web_questions", &dir, config.split)?;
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
		config: &WebQuestionsConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		Ok(Self {
			data: RecordData::upload(engine, FIELDS, &decoded, Vec::new(), false)?,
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
			.ok_or_else(|| oa::Error::invalid_argument("web_questions field index out of range"))
	}

	/// `[N, K]` F32 `utterance` field, zero-padded.
	///
	/// # Errors
	///
	/// Returns `invalid_argument` when the field index is out of range.
	pub fn utterance(&self) -> Result<&Matrix> {
		self.field(0)
	}

	/// `[N, K]` F32 `targetValue` field — the Freebase answer
	/// s-expression, zero-padded.
	///
	/// # Errors
	///
	/// Returns `invalid_argument` when the field index is out of range.
	pub fn target_value(&self) -> Result<&Matrix> {
		self.field(1)
	}

	/// `[N, K]` F32 `url` field, zero-padded.
	///
	/// # Errors
	///
	/// Returns `invalid_argument` when the field index is out of range.
	pub fn url(&self) -> Result<&Matrix> {
		self.field(2)
	}

	/// The selected split.
	#[must_use]
	pub const fn split(&self) -> WebQuestionsSplit {
		self.split
	}
}

impl Dataset for WebQuestions {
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
