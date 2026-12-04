//! Efron & Morris 1975 batting table as an unsplit [`oa::data::Dataset`].
//!
//! `efron-morris-75-data.tsv` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `efron_morris75/1.0.0`. The pack carries the eighteen players'
//! eight numeric fields in one `[18, 8]` F32 matrix, the TFDS field
//! order, and each player's `FirstName LastName` as host metadata.
//! `get_item` returns one `[8]` F32 row; there are no labels.

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};

#[path = "efron_morris75.gen.rs"]
mod generated;

pub(crate) use generated::EFRON_MORRIS75_PACK;
pub use generated::EfronMorris75Config;

/// Numeric column names in [`features`](EfronMorris75::features)
/// column order — the eight TFDS numeric fields.
pub const FIELDS: &[&str] = &[
	"At-Bats",
	"Hits",
	"BattingAverage",
	"RemainingAt-Bats",
	"RemainingAverage",
	"SeasonAt-Bats",
	"SeasonHits",
	"SeasonAverage",
];

/// Efron & Morris 1975 batting statistics: 18 players x 8 numeric
/// fields, unsplit.
///
/// `get_item` returns a `[8]` F32 field row in [`FIELDS`] order;
/// `names()[i]` is `"FirstName LastName"` for row `i`. There are no
/// labels — the table is a statistics example corpus, not a
/// supervised task.
pub struct EfronMorris75 {
	features: Matrix,
	names: Vec<String>,
}

impl EfronMorris75 {
	/// Fetch, verify, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors and TSV parse errors.
	pub fn decode(config: &EfronMorris75Config) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &EfronMorris75Config,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&EFRON_MORRIS75_PACK, &root, progress)?;
		let tsv = std::fs::read(dir.join("efron-morris-75-data.tsv"))
			.map_err(|error| Error::io("read efron_morris75 tsv", error))?;
		let rows = crate::core::csv::parse_delimited("efron_morris75", &tsv, '\t')?;
		let mut names = Vec::with_capacity(rows.len() - 1);
		let mut features = Vec::with_capacity((rows.len() - 1) * FIELDS.len());
		for (row, record) in rows.iter().enumerate().skip(1) {
			if record.len() != 10 {
				return Err(Error::data_loss(format!(
					"efron_morris75 row {row} has {} fields, expected 10",
					record.len()
				)));
			}
			names.push(format!("{} {}", record[0], record[1]));
			for column in record.iter().skip(2) {
				features.push(column.parse::<f32>().map_err(|_| {
					Error::data_loss(format!(
						"efron_morris75 row {row} column '{column}' is not numeric"
					))
				})?);
			}
		}
		Ok(Decoded {
			matrices: vec![MatrixData {
				name: "features",
				shape: vec![names.len(), FIELDS.len()],
				values: features,
			}],
			text: Some(format!("{}\n", names.join("\n"))),
			seq_len: 0,
		})
	}

	/// [`load_on`](Self::load_on) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`load_on`](Self::load_on), plus `Cancelled`
	/// when the callback aborts a fetch.
	pub fn load_with_progress_on(
		engine: &Runtime,
		config: &EfronMorris75Config,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		let names = decoded
			.text
			.as_deref()
			.unwrap_or_default()
			.lines()
			.map(str::to_owned)
			.collect();
		Ok(Self {
			features: decoded.upload("features", engine)?,
			names,
		})
	}

	/// Full `[18, 8]` F32 numeric matrix on the owning engine;
	/// column order is [`FIELDS`].
	#[must_use]
	pub const fn features(&self) -> &Matrix {
		&self.features
	}

	/// `"FirstName LastName"` per row in feature order.
	#[must_use]
	pub fn names(&self) -> &[String] {
		&self.names
	}
}

impl Dataset for EfronMorris75 {
	fn len(&self) -> i64 {
		i64::try_from(self.names.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		if index < 0 || index >= self.len() {
			return Err(Error::out_of_range(format!(
				"efron_morris75 row index {index} out of range 0..{}",
				self.names.len()
			)));
		}
		matrix::slice(&self.features, 0, index, index + 1)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		Ok(Sample::new(self.get_item(index)?))
	}
}
