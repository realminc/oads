//! BillSum v3 in the three TFDS splits. UTF-8 stays on the host until a
//! sample is requested as U8 text and summary matrices.

use std::io::{BufRead, BufReader};

use oa::data::{Dataset, Sample};
use oa::{Error, Matrix, Result, Runtime};
use serde::{Deserialize, Serialize};

use crate::core::decode::Decoded;
use crate::core::extract::with_zip_member_reader;
use crate::core::pack::{self, FetchProgress};

#[path = "billsum.gen.rs"]
mod generated;

pub(crate) use generated::BILLSUM_PACK;
pub use generated::{BillSumConfig, BillSumSplit};

/// One BillSum record with the three TFDS fields.
#[derive(Deserialize, Serialize)]
pub struct BillSumRecord {
	/// Original bill text.
	pub text: String,
	/// Reference summary.
	pub summary: String,
	/// Bill title.
	pub title: String,
}

/// Host-resident records with lazy uploads on the owning runtime.
pub struct BillSum {
	records: Vec<BillSumRecord>,
	runtime: Runtime,
}

impl BillSum {
	/// Fetch and decode the selected split as a JSON array in `Decoded::text`.
	///
	/// # Errors
	///
	/// Returns cache, archive, or decode errors.
	pub fn decode(config: &BillSumConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// Decode the selected split and report fetch progress.
	///
	/// # Errors
	///
	/// Returns decode errors or cancellation from the callback.
	pub fn decode_with_progress(
		config: &BillSumConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let records = decode_records(config, progress)?;
		let text = serde_json::to_string(&records)
			.map_err(|error| Error::internal(format!("encode BillSum records: {error}")))?;
		Ok(Decoded {
			text: Some(text),
			matrices: Vec::new(),
			seq_len: 0,
		})
	}

	/// Index the selected split on the host and use `runtime` for sample uploads.
	///
	/// # Errors
	///
	/// Returns cache, archive, or decode errors, including fetch cancellation.
	pub fn load_with_progress_on(
		runtime: &Runtime,
		config: &BillSumConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		Ok(Self {
			records: decode_records(config, progress)?,
			runtime: runtime.clone(),
		})
	}

	/// Borrow the three original UTF-8 fields for one row.
	///
	/// # Errors
	///
	/// Returns an error for an index outside the selected split.
	pub fn record(&self, index: i64) -> Result<&BillSumRecord> {
		usize::try_from(index)
			.ok()
			.and_then(|index| self.records.get(index))
			.ok_or_else(|| Error::out_of_range("BillSum index is outside the selected split"))
	}
}

impl Dataset for BillSum {
	fn len(&self) -> i64 {
		self.records.len() as i64
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		let text = self.record(index)?.text.as_bytes();
		Matrix::new_from_slice_on(&self.runtime, [text.len()], text)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let record = self.record(index)?;
		let text = record.text.as_bytes();
		let summary = record.summary.as_bytes();
		Ok(Sample::new_with_label(
			Matrix::new_from_slice_on(&self.runtime, [text.len()], text)?,
			Matrix::new_from_slice_on(&self.runtime, [summary.len()], summary)?,
		))
	}
}

fn decode_records(
	config: &BillSumConfig,
	progress: &mut impl FnMut(FetchProgress) -> bool,
) -> Result<Vec<BillSumRecord>> {
	let root = match &config.cache_dir {
		Some(dir) => dir.clone(),
		None => pack::data_root()?,
	};
	let dir = pack::ensure_pack_with_progress(&BILLSUM_PACK, &root, progress)?;
	let (member, expected_rows) = match config.split {
		BillSumSplit::Train => ("us_train_data_final_OFFICIAL.jsonl", 18_949),
		BillSumSplit::Test => ("us_test_data_final_OFFICIAL.jsonl", 3_269),
		BillSumSplit::CaTest => ("ca_test_data_final_OFFICIAL.jsonl", 1_237),
	};
	let count = config.count.unwrap_or(expected_rows).min(expected_rows);
	with_zip_member_reader(
		&dir.join(BILLSUM_PACK.files[0].name),
		member,
		|reader, expected_bytes| {
			let mut reader = BufReader::with_capacity(1024 * 1024, reader);
			let mut consumed = 0u64;
			let mut records = Vec::with_capacity(count);
			let mut line = String::new();
			for index in 0..count {
				let read = reader
					.read_line(&mut line)
					.map_err(|error| Error::io("read BillSum JSONL", error))?;
				if read == 0 {
					return Err(Error::data_loss(format!(
						"BillSum {member} ends before row {}",
						index + 1
					)));
				}
				consumed += read as u64;
				let record = serde_json::from_str(&line).map_err(|error| {
					Error::data_loss(format!("BillSum {member} row {}: {error}", index + 1))
				})?;
				records.push(record);
				line.clear();
			}
			if count == expected_rows
				&& (consumed != expected_bytes
					|| !reader
						.fill_buf()
						.map_err(|error| Error::io("check BillSum member end", error))?
						.is_empty())
			{
				return Err(Error::data_loss(format!(
					"BillSum {member} does not match its declared size and row count"
				)));
			}
			Ok(records)
		},
	)
}
