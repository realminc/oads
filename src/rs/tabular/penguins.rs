//! Palmer Penguins processed feature table as a device-resident
//! [`oa::data::Dataset`].
//!
//! `penguins_processed.csv` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under `penguins/1.0.0`;
//! it decodes to a `[334, 4]` F32 feature matrix (min-max normalized culmen
//! length/depth, flipper length, and body mass) and a `[334]` F32 label
//! matrix of species indices `0..=2` into [`SPECIES`]. The pack carries all
//! 334 rows unsplit — partition with [`oa::data::random_split`]. Per-sample
//! slices collate to `[B, 4]` batches through [`oa::data`].

use oa::data::{Dataset, MatrixDataset, Sample};
use oa::matrix::Matrix;
use oa::{Error, Result, Runtime};

use crate::core::csv;
use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};

#[path = "penguins.gen.rs"]
mod generated;

pub(crate) use generated::PENGUINS_PACK;
pub use generated::{FEATURE_COUNT, PenguinsConfig, SPECIES};

/// Device-resident Palmer Penguins dataset implementing
/// [`oa::data::Dataset`].
///
/// `features()` is `[334, 4]` F32 and `labels()` is `[334]` F32 species
/// indices `0..=2` into [`SPECIES`].
pub struct Penguins {
	dataset: MatrixDataset,
}

impl Penguins {
	/// Fetch, verify, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, CSV decode errors, and an
	/// error when a row does not carry a species label and four numeric
	/// features.
	pub fn decode(config: &PenguinsConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled` when
	/// `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &PenguinsConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&PENGUINS_PACK, &root, progress)?;
		let bytes = std::fs::read(dir.join("penguins_processed.csv"))
			.map_err(|error| Error::io("read penguins table", error))?;
		let rows = csv::parse("penguins", &bytes)?;
		if rows.len() != 335 {
			return Err(Error::data_loss(format!(
				"penguins csv holds {} rows, expected 334 + header",
				rows.len()
			)));
		}

		let mut features = Vec::with_capacity(334 * FEATURE_COUNT);
		let mut labels = Vec::with_capacity(334);
		for record in &rows[1..] {
			if record.len() != FEATURE_COUNT + 1 {
				return Err(Error::data_loss(format!(
					"penguins row holds {} fields, expected {}",
					record.len(),
					FEATURE_COUNT + 1
				)));
			}
			labels.push(class_index(&record[0])?);
			for field in &record[1..] {
				features.push(
					field
						.parse::<f32>()
						.map_err(|_| Error::data_loss(format!("penguins feature '{field}' is not numeric")))?,
				);
			}
		}
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "features",
					shape: vec![labels.len(), FEATURE_COUNT],
					values: features,
				},
				MatrixData {
					name: "labels",
					shape: vec![labels.len()],
					values: labels,
				},
			],
			text: None,
			seq_len: 0,
		})
	}

	/// [`load_on`](Self::load_on) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`load_on`](Self::load_on), plus `Cancelled` when
	/// the callback aborts a fetch.
	pub fn load_with_progress_on(
		engine: &Runtime,
		config: &PenguinsConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		Ok(Self {
			dataset: MatrixDataset::new(
				decoded.upload("features", engine)?,
				decoded.upload("labels", engine)?,
			)?,
		})
	}

	/// Full `[334, 4]` F32 feature matrix on the owning engine.
	#[must_use]
	pub const fn features(&self) -> &Matrix {
		self.dataset.x()
	}

	/// Full `[334]` F32 label matrix on the owning engine; indices into
	/// [`SPECIES`].
	#[must_use]
	pub const fn labels(&self) -> &Matrix {
		self.dataset.y()
	}
}

impl Dataset for Penguins {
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

fn class_index(species: &str) -> Result<f32> {
	species
		.parse::<u8>()
		.ok()
		.filter(|&index| (index as usize) < SPECIES.len())
		.map(f32::from)
		.ok_or_else(|| Error::data_loss(format!("penguins species '{species}' is unknown")))
}
