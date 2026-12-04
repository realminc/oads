//! Free Spoken Digit Dataset v1.0.9 in TFDS field order and sample rate.
//! Filename order is deterministic. PCM16 converts to F32 divided by 32768,
//! with zero padding after the original sample count.

use oa::data::{Dataset, MatrixDataset, Sample};
use oa::{Error, Matrix, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "spoken_digit.gen.rs"]
mod generated;

use generated::SAMPLE_RATE;
pub(crate) use generated::SPOKEN_DIGIT_PACK;
pub use generated::SpokenDigitConfig;

const RECORDINGS: &str = "free-spoken-digit-dataset-1.0.9/recordings/";
const CLIP_COUNT: usize = 2_500;

/// One device-resident training split with digit targets and recording metadata.
pub struct SpokenDigit {
	dataset: MatrixDataset,
	lengths: Matrix,
	filenames: Vec<String>,
}

impl SpokenDigit {
	/// Sample rate of the pinned mono recordings in hertz.
	pub const SAMPLE_RATE: u32 = SAMPLE_RATE;

	/// Fetch, verify, and decode all 2,500 clips.
	///
	/// # Errors
	///
	/// Returns cache, archive, or waveform decode errors.
	pub fn decode(config: &SpokenDigitConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// Decode the recordings while reporting fetch progress.
	///
	/// # Errors
	///
	/// Returns cache and decode errors, including fetch cancellation.
	pub fn decode_with_progress(
		config: &SpokenDigitConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let directory = pack::ensure_pack_with_progress(&SPOKEN_DIGIT_PACK, &root, progress)?;
		let mut clips = Vec::with_capacity(CLIP_COUNT);
		extract::walk_tar_gz(
			&directory.join(SPOKEN_DIGIT_PACK.files[0].name),
			|name, bytes| {
				let Some(filename) = name
					.strip_prefix(RECORDINGS)
					.filter(|name| name.ends_with(".wav"))
				else {
					return Ok(());
				};
				let digit = filename
					.split_once('_')
					.and_then(|(digit, _)| digit.parse::<u8>().ok())
					.filter(|&digit| digit < 10)
					.ok_or_else(|| Error::data_loss(format!("spoken_digit: invalid label in {filename}")))?;
				let view = wav::parse(bytes)?;
				if view.sample_rate != SAMPLE_RATE
					|| view.channels != 1
					|| view.bits_per_sample != 16
					|| view.pcm.is_empty()
					|| !view.pcm.len().is_multiple_of(2)
				{
					return Err(Error::data_loss(format!(
						"spoken_digit: invalid mono PCM16 in {filename}"
					)));
				}
				let samples: Vec<_> = view
					.pcm
					.as_chunks::<2>()
					.0
					.iter()
					.map(|&pair| f32::from(i16::from_le_bytes(pair)) / 32_768.0)
					.collect();
				clips.push((filename.to_owned(), digit, samples));
				Ok(())
			},
		)?;
		if clips.len() != CLIP_COUNT {
			return Err(Error::data_loss(format!(
				"spoken_digit: expected {CLIP_COUNT} clips, found {}",
				clips.len()
			)));
		}
		clips.sort_unstable_by(|left, right| left.0.cmp(&right.0));
		let width = clips.iter().map(|clip| clip.2.len()).max().unwrap_or(0);
		let mut waveforms = vec![0.0; CLIP_COUNT * width];
		let mut lengths = Vec::with_capacity(CLIP_COUNT);
		let mut labels = Vec::with_capacity(CLIP_COUNT);
		let mut filenames = Vec::with_capacity(CLIP_COUNT);
		for (row, (filename, digit, samples)) in clips.into_iter().enumerate() {
			let start = row * width;
			waveforms[start..start + samples.len()].copy_from_slice(&samples);
			lengths.push(samples.len() as f32);
			labels.push(f32::from(digit));
			filenames.push(filename);
		}
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "waveforms",
					shape: vec![CLIP_COUNT, 1, width],
					values: waveforms,
				},
				MatrixData {
					name: "lengths",
					shape: vec![CLIP_COUNT],
					values: lengths,
				},
				MatrixData {
					name: "labels",
					shape: vec![CLIP_COUNT],
					values: labels,
				},
			],
			text: Some(filenames.join("\n")),
			seq_len: 0,
		})
	}

	/// Load clips and metadata on an explicit runtime and report fetch progress.
	///
	/// # Errors
	///
	/// Returns fetch, decode, or upload errors.
	pub fn load_with_progress_on(
		runtime: &Runtime,
		config: &SpokenDigitConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		let filenames = decoded
			.text
			.as_deref()
			.ok_or_else(|| Error::internal("spoken_digit decode omitted filenames"))?
			.lines()
			.map(str::to_owned)
			.collect();
		Ok(Self {
			dataset: MatrixDataset::new(
				decoded.upload("waveforms", runtime)?,
				decoded.upload("labels", runtime)?,
			)?,
			lengths: decoded.upload("lengths", runtime)?,
			filenames,
		})
	}

	/// Padded `[N, 1, T]` F32 waveforms at 8,000 Hz.
	#[must_use]
	pub const fn waveforms(&self) -> &Matrix {
		self.dataset.x()
	}

	/// Original sample counts in row order.
	#[must_use]
	pub const fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Digit identifiers in `0..=9` stored as F32.
	#[must_use]
	pub const fn labels(&self) -> &Matrix {
		self.dataset.y()
	}

	/// Source WAV filenames in row order.
	#[must_use]
	pub fn filenames(&self) -> &[String] {
		&self.filenames
	}
}

impl Dataset for SpokenDigit {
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
