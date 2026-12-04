//! MedMNIST PneumoniaMNIST pediatric chest X-rays.
//!
//! `pneumoniamnist.npz` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `pneumonia_mnist/1.0.0` and decoded with the bounded ZIP walker plus
//! u8 `.npy` reader. Selected split arrays upload as one
//! `[N, 1, 28, 28]` F32 image matrix and one `[N]` F32 label matrix;
//! [`oa::data::Dataset::get_item`] returns the `[1, 28, 28]` CHW slice.
//! Split and label order match TFDS `pneumonia_mnist` 1.0.0.

use oa::data::{Dataset, MatrixDataset, Sample};
use oa::matrix::Matrix;
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, npy};

#[path = "pneumonia_mnist.gen.rs"]
mod generated;

pub(crate) use generated::PNEUMONIA_MNIST_PACK;
pub use generated::{NAMES, PneumoniaMnistConfig, PneumoniaMnistSplit};

fn member_names(split: PneumoniaMnistSplit) -> (&'static str, &'static str) {
	match split {
		PneumoniaMnistSplit::Train => ("train_images.npy", "train_labels.npy"),
		PneumoniaMnistSplit::Validation => ("val_images.npy", "val_labels.npy"),
		PneumoniaMnistSplit::Test => ("test_images.npy", "test_labels.npy"),
	}
}

fn images_from_npy(name: &str, bytes: &[u8], normalize: bool) -> Result<MatrixData> {
	let array = npy::read("pneumonia_mnist", bytes)?;
	if array.shape.len() != 3 || array.shape[1..] != [28, 28] {
		return Err(Error::data_loss(format!(
			"pneumonia_mnist {name} is not [N, 28, 28] u8"
		)));
	}
	let scale = if normalize { 1.0 / 255.0 } else { 1.0 };
	Ok(MatrixData {
		name: "images",
		shape: vec![array.shape[0], 1, 28, 28],
		values: array.data.iter().map(|&v| f32::from(v) * scale).collect(),
	})
}

fn labels_from_npy(name: &str, bytes: &[u8]) -> Result<MatrixData> {
	let array = npy::read("pneumonia_mnist", bytes)?;
	if array.shape.len() != 2 || array.shape[1] != 1 {
		return Err(Error::data_loss(format!(
			"pneumonia_mnist {name} is not [N, 1] u8"
		)));
	}
	Ok(MatrixData {
		name: "labels",
		shape: vec![array.shape[0]],
		values: array.data.iter().map(|&v| f32::from(v)).collect(),
	})
}

fn decode_split(
	dir: &std::path::Path,
	split: PneumoniaMnistSplit,
	normalize: bool,
) -> Result<Decoded> {
	let zip = std::fs::read(dir.join("pneumoniamnist.npz"))
		.map_err(|error| Error::io("read pneumoniamnist.npz", error))?;
	let (image_name, label_name) = member_names(split);
	let mut images = None;
	let mut labels = None;
	extract::walk_zip(&zip, |name, bytes| {
		if name == image_name {
			images = Some(images_from_npy(name, bytes, normalize)?);
		} else if name == label_name {
			labels = Some(labels_from_npy(name, bytes)?);
		}
		Ok(())
	})?;
	let images =
		images.ok_or_else(|| Error::data_loss(format!("pneumonia_mnist misses {image_name}")))?;
	let labels =
		labels.ok_or_else(|| Error::data_loss(format!("pneumonia_mnist misses {label_name}")))?;
	if images.shape[0] != labels.shape[0] {
		return Err(Error::data_loss(format!(
			"pneumonia_mnist split has {} images but {} labels",
			images.shape[0], labels.shape[0]
		)));
	}
	Ok(Decoded {
		matrices: vec![images, labels],
		text: None,
		seq_len: 0,
	})
}

/// Device-resident PneumoniaMNIST split implementing [`oa::data::Dataset`].
///
/// `images()` is `[N, 1, 28, 28]` F32 NCHW and `labels()` is `[N]` F32
/// class indices: 0 is `Normal`, 1 is `Pneumonia`.
pub struct PneumoniaMnist {
	dataset: MatrixDataset,
	split: PneumoniaMnistSplit,
}

impl PneumoniaMnist {
	/// Fetch, verify, and decode the selected split on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, ZIP decode errors, `.npy`
	/// decode errors, and an error when image and label counts disagree.
	pub fn decode(config: &PneumoniaMnistConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled` when
	/// `progress` aborts a fetch.
	pub fn decode_with_progress(
		config: &PneumoniaMnistConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&PNEUMONIA_MNIST_PACK, &root, progress)?;
		decode_split(&dir, config.split, config.normalize)
	}

	/// [`load_on`](Self::load_on) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`load_on`](Self::load_on), plus `Cancelled` when
	/// `progress` aborts a fetch.
	pub fn load_with_progress_on(
		engine: &Runtime,
		config: &PneumoniaMnistConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		Self::new(
			decoded.upload("images", engine)?,
			decoded.upload("labels", engine)?,
			config.split,
		)
	}

	/// Wrap caller-owned matrices as a PneumoniaMNIST dataset.
	///
	/// `images` must be rank-4 `[N, C, H, W]` F32 and `labels` rank-1 `[N]`
	/// F32 on the same engine.
	///
	/// # Errors
	///
	/// Returns an error for a non-rank-4 image matrix, plus the count,
	/// dtype, and engine errors of [`MatrixDataset::new`].
	pub fn new(images: Matrix, labels: Matrix, split: PneumoniaMnistSplit) -> Result<Self> {
		if images.shape().len() != 4 {
			return Err(Error::invalid_argument(
				"pneumonia_mnist requires [N, C, H, W] images",
			));
		}
		Ok(Self {
			dataset: MatrixDataset::new(images, labels)?,
			split,
		})
	}

	/// Full `[N, 1, 28, 28]` F32 image matrix on the owning engine.
	#[must_use]
	pub const fn images(&self) -> &Matrix {
		self.dataset.x()
	}

	/// Full `[N]` F32 label matrix on the owning engine.
	#[must_use]
	pub const fn labels(&self) -> &Matrix {
		self.dataset.y()
	}

	/// The split this dataset was materialized from.
	#[must_use]
	pub const fn split(&self) -> PneumoniaMnistSplit {
		self.split
	}
}

impl Dataset for PneumoniaMnist {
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
