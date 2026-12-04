//! UCI Wine Quality CSV records using the TFDS wine_quality field order.

use oa::{Error, Result};

use crate::core::csv;
use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress, Pack};
use crate::tabular::scale::normalize_columns;
use std::path::Path;

const HEADER: [&str; 12] = [
	"fixed acidity",
	"volatile acidity",
	"citric acid",
	"residual sugar",
	"chlorides",
	"free sulfur dioxide",
	"total sulfur dioxide",
	"density",
	"pH",
	"sulphates",
	"alcohol",
	"quality",
];

pub(crate) fn decode(
	pack: &Pack,
	cache_dir: Option<&Path>,
	normalize: bool,
	feature_count: usize,
	row_count: usize,
	progress: &mut impl FnMut(FetchProgress) -> bool,
) -> Result<Decoded> {
	let root = match cache_dir {
		Some(path) => path.to_owned(),
		None => pack::data_root()?,
	};
	let directory = pack::ensure_pack_with_progress(pack, &root, progress)?;
	let data = std::fs::read(directory.join(pack.files[0].name))
		.map_err(|error| Error::io("read Wine Quality CSV", error))?;
	let records = csv::parse_delimited(pack.name, &data, ';')?;
	let mut records = records.into_iter();
	if records
		.next()
		.as_deref()
		.is_none_or(|header| header != HEADER)
	{
		return Err(Error::data_loss(
			"Wine Quality CSV header does not match the schema",
		));
	}
	if records.len() != row_count {
		return Err(Error::data_loss(format!(
			"Wine Quality CSV has {} rows, expected {row_count}",
			records.len()
		)));
	}

	let mut features = Vec::with_capacity(row_count * feature_count);
	let mut labels = Vec::with_capacity(row_count);
	for (index, row) in records.enumerate() {
		let row_number = index + 2;
		let Some((score, values)) = row
			.split_last()
			.filter(|(_, values)| values.len() == feature_count)
		else {
			return Err(Error::data_loss(format!(
				"Wine Quality row {row_number} has the wrong width"
			)));
		};
		for field in values {
			let value = field
				.parse::<f32>()
				.ok()
				.filter(|value| value.is_finite())
				.ok_or_else(|| {
					Error::data_loss(format!(
						"Wine Quality row {row_number} has a nonnumeric feature"
					))
				})?;
			features.push(value);
		}
		let score = score
			.parse::<u8>()
			.ok()
			.filter(|&score| score <= 10)
			.ok_or_else(|| {
				Error::data_loss(format!(
					"Wine Quality row {row_number} has an invalid quality score"
				))
			})?;
		labels.push(f32::from(score));
	}
	if normalize {
		normalize_columns(&mut features, feature_count);
	}
	Ok(Decoded {
		matrices: vec![
			MatrixData {
				name: "features",
				shape: vec![row_count, feature_count],
				values: features,
			},
			MatrixData {
				name: "labels",
				shape: vec![row_count],
				values: labels,
			},
		],
		text: None,
		seq_len: 0,
	})
}

macro_rules! loader {
	($name:ident, $config:ident, $pack:ident) => {
		use crate::core::decode::Decoded;
		use crate::core::pack::FetchProgress;
		use oa::data::{Dataset, MatrixDataset, Sample};
		use oa::{Matrix, Result, Runtime};

		/// Device-resident Wine Quality features and ordinal scores.
		pub struct $name {
			dataset: MatrixDataset,
		}

		impl $name {
			/// Fetch, verify, and decode the full unsplit pack.
			///
			/// # Errors
			///
			/// Returns cache, fetch, or CSV decode errors.
			pub fn decode(config: &$config) -> Result<Decoded> {
				Self::decode_with_progress(config, &mut |_| true)
			}

			/// Decode the pack and report fetch progress.
			///
			/// # Errors
			///
			/// Returns fetch and decode errors, including cancellation.
			pub fn decode_with_progress(
				config: &$config,
				progress: &mut impl FnMut(FetchProgress) -> bool,
			) -> Result<Decoded> {
				super::wine_quality::decode(
					&$pack,
					config.cache_dir.as_deref(),
					config.normalize,
					FEATURE_COUNT,
					ROW_COUNT,
					progress,
				)
			}

			/// Load the pack onto a selected runtime and report fetch progress.
			///
			/// # Errors
			///
			/// Returns fetch, decode, and device upload errors.
			pub fn load_with_progress_on(
				runtime: &Runtime,
				config: &$config,
				progress: &mut impl FnMut(FetchProgress) -> bool,
			) -> Result<Self> {
				let decoded = Self::decode_with_progress(config, progress)?;
				Ok(Self {
					dataset: MatrixDataset::new(
						decoded.upload("features", runtime)?,
						decoded.upload("labels", runtime)?,
					)?,
				})
			}

			/// Eleven F32 measurements per row in the upstream column order.
			#[must_use]
			pub const fn features(&self) -> &Matrix {
				self.dataset.x()
			}

			/// Original quality scores as F32 values on the 0–10 scale.
			#[must_use]
			pub const fn labels(&self) -> &Matrix {
				self.dataset.y()
			}
		}

		impl Dataset for $name {
			fn len(&self) -> i64 {
				self.dataset.len()
			}

			fn get_item(&self, index: i64) -> Result<Matrix> {
				self.dataset.get_item(index)
			}

			fn get_sample(&self, index: i64) -> Result<Sample> {
				self.dataset.get_sample(index)
			}
		}
	};
}

pub(crate) use loader;
