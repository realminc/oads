//! RAVDESS emotional speech audio as a lazy [`oa::data::Dataset`].
//!
//! `Audio_Speech_Actors_01-24.zip` (Zenodo 1188976) is materialized
//! through [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `ravdess_speech/1.0.0`. First load streams the zip to land clips
//! under `extracted/wav/` (the five stereo upstream clips are
//! downmixed, so the cache is uniformly 48 kHz mono PCM16) and writes
//! `extracted/index.csv`
//! (`stem,emotion,intensity,statement,repetition,actor,samples`) from
//! the filename encoding. Only `[N]` F32 label, intensity, statement,
//! repetition, actor, and sample-count matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, T]` F32
//! mono waveform through [`oa::audio`]. Licensed CC BY-NC-SA 4.0.

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "ravdess_speech.gen.rs"]
mod generated;

pub(crate) use generated::RAVDESS_SPEECH_PACK;
pub use generated::RavdessSpeechConfig;

const PACK_DIR: &str = "ravdess_speech/1.0.0";
const ZIP_MEMBER: &str = "Audio_Speech_Actors_01-24.zip";
const SAMPLE_RATE: usize = 48000;

/// RAVDESS emotion names in label order — label `i` names
/// `EMOTIONS[i]`.
pub const EMOTIONS: &[&str] = &[
	"neutral",
	"calm",
	"happy",
	"sad",
	"angry",
	"fearful",
	"disgust",
	"surprised",
];

/// RAVDESS statement lexemes in index order — statement `i` names
/// `STATEMENTS[i - 1]`.
pub const STATEMENTS: &[&str] = &[
	"Kids are talking by the door",
	"Dogs are sitting by the door",
];

/// RAVDESS speech audio: 1,440 clips, 24 actors x 60, 8 emotions,
/// 2 statements x 2 intensities x 2 repetitions, unsplit.
///
/// `get_item` lazily decodes a `[1, T]` F32 mono waveform at
/// 48 kHz; `labels()` is the resident `[N]` F32 emotion index into
/// [`EMOTIONS`], `actors()` the `[N]` actor ids 1..=24, and
/// `lengths()` the `[N]` sample counts.
pub struct RavdessSpeech {
	labels: Matrix,
	intensities: Matrix,
	statements: Matrix,
	repetitions: Matrix,
	actors: Matrix,
	lengths: Matrix,
	clips: Vec<String>,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl RavdessSpeech {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, zip decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &RavdessSpeechConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &RavdessSpeechConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&RAVDESS_SPEECH_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archive(&dir, &extracted)?;
		}

		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read ravdess index", error))?;
		let rows = crate::core::csv::parse("ravdess_speech", &index)?;
		let mut labels = Vec::with_capacity(rows.len());
		let mut intensities = Vec::with_capacity(rows.len());
		let mut statements = Vec::with_capacity(rows.len());
		let mut repetitions = Vec::with_capacity(rows.len());
		let mut actors = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			if record.len() != 7 {
				return Err(Error::data_loss(format!(
					"ravdess index row {row} has {} fields, expected 7",
					record.len()
				)));
			}
			for (column, out) in [
				(&record[1], &mut labels),
				(&record[2], &mut intensities),
				(&record[3], &mut statements),
				(&record[4], &mut repetitions),
				(&record[5], &mut actors),
				(&record[6], &mut lengths),
			] {
				out.push(column.parse::<f32>().map_err(|_| {
					Error::data_loss(format!("ravdess index row {row} field is not numeric"))
				})?);
			}
		}
		let matrices = [
			("labels", labels),
			("intensities", intensities),
			("statements", statements),
			("repetitions", repetitions),
			("actors", actors),
			("lengths", lengths),
		];
		Ok(Decoded {
			matrices: matrices
				.into_iter()
				.map(|(name, values)| MatrixData {
					name,
					shape: vec![values.len()],
					values,
				})
				.collect(),
			text: None,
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
		config: &RavdessSpeechConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read ravdess index", error))?;
		let rows = crate::core::csv::parse("ravdess_speech", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		Ok(Self {
			labels: decoded.upload("labels", engine)?,
			intensities: decoded.upload("intensities", engine)?,
			statements: decoded.upload("statements", engine)?,
			repetitions: decoded.upload("repetitions", engine)?,
			actors: decoded.upload("actors", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			clips,
			wav_dir: extracted.join("wav"),
			engine: engine.clone(),
		})
	}

	/// Resident `[N]` F32 emotion indices 0..=7 into [`EMOTIONS`].
	#[must_use]
	pub fn labels(&self) -> &Matrix {
		&self.labels
	}

	/// Resident `[N]` F32 intensities (1 = normal, 2 = strong).
	#[must_use]
	pub fn intensities(&self) -> &Matrix {
		&self.intensities
	}

	/// Resident `[N]` F32 statement ids 1..=2 into [`STATEMENTS`].
	#[must_use]
	pub fn statements(&self) -> &Matrix {
		&self.statements
	}

	/// Resident `[N]` F32 repetition ids 1..=2.
	#[must_use]
	pub fn repetitions(&self) -> &Matrix {
		&self.repetitions
	}

	/// Resident `[N]` F32 actor ids 1..=24 (odd = male, even = female).
	#[must_use]
	pub fn actors(&self) -> &Matrix {
		&self.actors
	}

	/// Resident `[N]` F32 per-clip sample counts for length bucketing.
	#[must_use]
	pub fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Clip stem for `index`, or `out_of_range`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn clip_id(&self, index: i64) -> Result<&String> {
		if index < 0 || index as usize >= self.clips.len() {
			return Err(Error::out_of_range(format!(
				"ravdess clip index {index} out of range 0..{}",
				self.clips.len()
			)));
		}
		Ok(&self.clips[index as usize])
	}

	/// Lazily decode clip `index` to a `[1, T]` F32 mono waveform on
	/// the owning engine.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index and the
	/// [`oa::audio::decode_file_on`] errors when the extracted clip is
	/// not 48 kHz mono WAV.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		let file = self.clip_id(index)?;
		let audio = oa::audio::decode_file_on(&self.engine, self.wav_dir.join(format!("{file}.wav")))?;
		if audio.sample_rate() != SAMPLE_RATE as u32 || audio.as_matrix().shape()[0] != 1 {
			return Err(Error::data_loss(format!(
				"ravdess clip {file} is not {SAMPLE_RATE} Hz mono WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for RavdessSpeech {
	fn len(&self) -> i64 {
		i64::try_from(self.clips.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.waveform(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.get_item(index)?;
		let y = matrix::slice(&self.labels, 0, index, index + 1)?;
		Ok(Sample::new_with_label(x, y))
	}
}

/// Materialize `extracted/index.csv` and `extracted/wav/*.wav` from
/// the verified zip. Idempotent: the caller only enters when
/// `index.csv` is absent.
fn extract_archive(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear ravdess partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create ravdess wav dir", error))?;
	let zip_path = dir.join(ZIP_MEMBER);

	let mut index = String::new();
	let mut count = 0_usize;
	extract::walk_zip_file(
		&zip_path,
		|name| name.ends_with(".wav") && !name.rsplit('/').next().unwrap_or(name).starts_with('.'),
		|name, data| {
			let file = name.rsplit('/').next().unwrap_or(name);
			let stem = file.strip_suffix(".wav").unwrap_or(file);
			let fields: Vec<&str> = stem.split('-').collect();
			if fields.len() != 7 || fields[0] != "03" || fields[1] != "01" {
				return Err(Error::data_loss(format!(
					"ravdess clip {stem} does not match the audio-speech filename encoding"
				)));
			}
			let mut numbers = [0_u32; 5];
			for (slot, field) in numbers.iter_mut().zip(fields.iter().skip(2)) {
				*slot = field.parse::<u32>().map_err(|_| {
					Error::data_loss(format!(
						"ravdess clip {stem} field '{field}' is not numeric"
					))
				})?;
			}
			let [emotion, intensity, statement, repetition, actor] = numbers;
			if !(1..=8).contains(&emotion)
				|| !(1..=2).contains(&intensity)
				|| !(1..=2).contains(&statement)
				|| !(1..=2).contains(&repetition)
				|| !(1..=24).contains(&actor)
			{
				return Err(Error::data_loss(format!(
					"ravdess clip {stem} carries out-of-range coding {emotion}-{intensity}-{statement}-{repetition}-{actor}"
				)));
			}
			let parsed = wav::parse(data)?;
			if parsed.sample_rate != SAMPLE_RATE as u32
				|| !(1..=2).contains(&parsed.channels)
				|| parsed.bits_per_sample != 16
			{
				return Err(Error::data_loss(format!(
					"ravdess clip {name} is {} Hz x {} x {}-bit, expected {SAMPLE_RATE} Hz mono/stereo PCM16",
					parsed.sample_rate, parsed.channels, parsed.bits_per_sample
				)));
			}
			// Five upstream clips are stereo; they land downmixed so the
			// extracted cache is uniformly 48 kHz mono PCM16.
			let (body, samples) = match wav::to_mono_pcm16(&parsed)? {
				Some(mono) => {
					let frames = mono.len().saturating_sub(44) / 2;
					(std::borrow::Cow::Owned(mono), frames)
				}
				None => (std::borrow::Cow::Borrowed(data), parsed.pcm.len() / 2),
			};
			index.push_str(&format!(
				"{stem},{},{intensity},{statement},{repetition},{actor},{samples}\n",
				emotion - 1
			));
			count += 1;
			std::fs::write(staging.join("wav").join(file), &body[..])
				.map_err(|error| Error::io("write ravdess clip", error))?;
			Ok(())
		},
	)?;
	if count != 1440 {
		return Err(Error::data_loss(format!(
			"ravdess archive carries {count} clips, expected 1440"
		)));
	}

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write ravdess index", error))?;
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("rename ravdess extract", error))?;
	Ok(())
}
