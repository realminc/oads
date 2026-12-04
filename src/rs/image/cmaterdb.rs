//! CMATERdb handwritten Indic numerals as a device-resident
//! [`oa::data::Dataset`].
//!
//! Six `<script>-numerals/{training,testing}-images.npz` members are
//! materialized through [`ensure_pack`](crate::core::pack::ensure_pack)
//! under `cmaterdb/1.0.0`. Each npz holds an `images.npy` `[N, 32, 32, 3]`
//! u8 array and a `labels.npy` `[N]` i64 array; decode transposes to
//! `[N, 3, 32, 32]` F32 NCHW with `[N]` F32 digit labels `0..=9`. Sample
//! counts are Bangla 5,000/1,000, Devanagari 2,500/500, and Telugu
//! 2,500/500 train/test. Per-sample `[1, 3, 32, 32]` slices collate to
//! NCHW batches through [`oa::data`].

use oa::data::{Dataset, MatrixDataset, Sample};
use oa::matrix::Matrix;
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::extract;
use crate::core::npy;
use crate::core::pack::{self, FetchProgress};

#[path = "cmaterdb.gen.rs"]
mod generated;

pub(crate) use generated::CMATERDB_PACK;
pub use generated::{CmaterdbConfig, CmaterdbSplit};

/// CMATERdb script selection for [`CmaterdbConfig`].
///
/// Each script decodes its own train/test npz pair; labels are the raw
/// digit class indices `0..=9` in every script.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CmaterdbScript {
	/// Bangla numerals — 5,000 train / 1,000 test images.
	#[default]
	Bangla,
	/// Devanagari numerals — 2,500 train / 500 test images.
	Devanagari,
	/// Telugu numerals — 2,500 train / 500 test images.
	Telugu,
}

impl CmaterdbScript {
	/// Upstream npz member prefix inside the pack directory.
	pub const fn member(self) -> &'static str {
		match self {
			Self::Bangla => "bangla-numerals",
			Self::Devanagari => "devanagari-numerals",
			Self::Telugu => "telugu-numerals",
		}
	}
}

fn member_name(script: CmaterdbScript, split: CmaterdbSplit) -> String {
	let kind = match split {
		CmaterdbSplit::Train => "training",
		CmaterdbSplit::Test => "testing",
	};
	format!("{}/{kind}-images.npz", script.member())
}

/// Device-resident CMATERdb split implementing [`oa::data::Dataset`].
///
/// `images()` is `[N, 3, 32, 32]` F32 NCHW and `labels()` is `[N]` F32
/// digit indices `0..=9`.
pub struct Cmaterdb {
	dataset: MatrixDataset,
	split: CmaterdbSplit,
	script: CmaterdbScript,
}

impl Cmaterdb {
	/// Fetch, verify, and decode the selected split on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, ZIP decode errors, `.npy`
	/// decode errors, and an error when image and label counts disagree.
	pub fn decode(config: &CmaterdbConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled` when
	/// `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &CmaterdbConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&CMATERDB_PACK, &root, progress)?;
		decode_split(&dir, config.script, config.split, config.normalize)
	}

	/// [`load_on`](Self::load_on) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`load_on`](Self::load_on), plus `Cancelled` when
	/// the callback aborts a fetch.
	pub fn load_with_progress_on(
		engine: &Runtime,
		config: &CmaterdbConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		Ok(Self {
			dataset: MatrixDataset::new(
				decoded.upload("images", engine)?,
				decoded.upload("labels", engine)?,
			)?,
			split: config.split,
			script: config.script,
		})
	}

	/// Full `[N, 3, 32, 32]` F32 NCHW image matrix on the owning engine.
	#[must_use]
	pub const fn images(&self) -> &Matrix {
		self.dataset.x()
	}

	/// Full `[N]` F32 digit-label matrix on the owning engine.
	#[must_use]
	pub const fn labels(&self) -> &Matrix {
		self.dataset.y()
	}

	/// Split this dataset was decoded from.
	#[must_use]
	pub const fn split(&self) -> CmaterdbSplit {
		self.split
	}

	/// Script this dataset was decoded from.
	#[must_use]
	pub const fn script(&self) -> CmaterdbScript {
		self.script
	}
}

impl Dataset for Cmaterdb {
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

fn images_from_npy(bytes: &[u8], normalize: bool) -> Result<MatrixData> {
	let array = npy::read("cmaterdb", bytes)?;
	if array.dtype != npy::NpyDtype::U8 || array.shape.len() != 4 || array.shape[1..] != [32, 32, 3] {
		return Err(Error::data_loss(
			"cmaterdb images.npy is not [N, 32, 32, 3] u8",
		));
	}
	let n = array.shape[0];
	let scale = if normalize { 1.0 / 255.0 } else { 1.0 };
	// HWC [N, 32, 32, 3] -> NCHW [N, 3, 32, 32].
	let mut values = vec![0.0_f32; array.data.len()];
	for (i, &v) in array.data.iter().enumerate() {
		let row = i / (32 * 32 * 3);
		let rem = i % (32 * 32 * 3);
		let pixel = rem / 3;
		let channel = rem % 3;
		values[row * 3 * 32 * 32 + channel * 32 * 32 + pixel] = f32::from(v) * scale;
	}
	Ok(MatrixData {
		name: "images",
		shape: vec![n, 3, 32, 32],
		values,
	})
}

fn labels_from_npy(bytes: &[u8]) -> Result<MatrixData> {
	let array = npy::read("cmaterdb", bytes)?;
	if array.dtype != npy::NpyDtype::I64 || array.shape.len() != 1 {
		return Err(Error::data_loss("cmaterdb labels.npy is not [N] i64"));
	}
	let raw = array.read_i64("cmaterdb")?;
	let mut values = Vec::with_capacity(raw.len());
	for label in &raw {
		if !(0..=9).contains(label) {
			return Err(Error::data_loss(format!(
				"cmaterdb label {label} is outside 0..=9"
			)));
		}
		values.push(*label as f32);
	}
	Ok(MatrixData {
		name: "labels",
		shape: vec![raw.len()],
		values,
	})
}

fn decode_split(
	dir: &std::path::Path,
	script: CmaterdbScript,
	split: CmaterdbSplit,
	normalize: bool,
) -> Result<Decoded> {
	let member = member_name(script, split);
	let zip = std::fs::read(dir.join(&member))
		.map_err(|error| Error::io("read cmaterdb npz member", error))?;
	let mut images = None;
	let mut labels = None;
	extract::walk_zip(&zip, |name, bytes| {
		if name == "images.npy" {
			images = Some(images_from_npy(bytes, normalize)?);
		} else if name == "labels.npy" {
			labels = Some(labels_from_npy(bytes)?);
		}
		Ok(())
	})?;
	let images = images.ok_or_else(|| Error::data_loss(format!("{member} misses images.npy")))?;
	let labels = labels.ok_or_else(|| Error::data_loss(format!("{member} misses labels.npy")))?;
	if images.shape[0] != labels.shape[0] {
		return Err(Error::data_loss(format!(
			"cmaterdb {member} has {} images but {} labels",
			images.shape[0], labels.shape[0]
		)));
	}
	Ok(Decoded {
		matrices: vec![images, labels],
		text: None,
		seq_len: 0,
	})
}
