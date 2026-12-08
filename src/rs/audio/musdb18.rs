//! MUSDB18 music source separation corpus as a lazy
//! [`oa::data::Dataset`].
//!
//! `musdb18hq.zip` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `musdb18/1.0.0`. First load streams the archive to land every stem
//! under `extracted/wav/<split>/<track>/<stem>.wav` and writes
//! `extracted/index.csv` (`split/track,split_idx,length`). Only `[N]`
//! F32 split and sample-count matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[2, T]` F32
//! stereo mixture waveform through [`oa::audio`]; [`Musdb18::stem`]
//! decodes any of the four separated sources.
//!
//! `splits()` carries the official train/test partition (100 train +
//! 50 test tracks, ~10 h at 44.1 kHz stereo PCM16). Licensed
//! CC BY-NC-SA 4.0 — research use only.

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "musdb18.gen.rs"]
mod generated;

pub(crate) use generated::MUSDB18_PACK;
pub use generated::{Musdb18Config, SAMPLE_RATE};

const PACK_DIR: &str = "musdb18/1.0.0";
const ZIP_MEMBER: &str = "musdb18hq.zip";
const SPLITS: [&str; 2] = ["train", "test"];
/// Stem names in upstream member order; `waveform` is `mixture`.
const STEMS: [&str; 5] = ["mixture", "drums", "bass", "other", "vocals"];

/// MUSDB18: 150 full-track stereo mixes with separated
/// drums/bass/other/vocals stems, 44.1 kHz stereo PCM16.
///
/// `get_item` lazily decodes the `[2, T]` F32 stereo `mixture` stem at
/// [`SAMPLE_RATE`] Hz; `splits()` is the resident `[N]` F32 split
/// index (0 = train, 1 = test) and `lengths()` the `[N]` sample
/// counts. [`stem`](Self::stem) decodes an individual source for
/// separation targets.
pub struct Musdb18 {
	splits: Matrix,
	lengths: Matrix,
	tracks: Vec<String>,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl Musdb18 {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, zip decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &Musdb18Config) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &Musdb18Config,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&MUSDB18_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archive(&dir, &extracted)?;
		}

		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read musdb18 index", error))?;
		let rows = crate::core::csv::parse("musdb18", &index)?;
		let mut splits = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			if record.len() != 3 {
				return Err(Error::data_loss(format!(
					"musdb18 index row {row} has {} fields, expected 3",
					record.len()
				)));
			}
			for (column, out) in [(&record[1], &mut splits), (&record[2], &mut lengths)] {
				out.push(column.parse::<f32>().map_err(|_| {
					Error::data_loss(format!("musdb18 index row {row} field is not numeric"))
				})?);
			}
		}
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "splits",
					shape: vec![splits.len()],
					values: splits,
				},
				MatrixData {
					name: "lengths",
					shape: vec![lengths.len()],
					values: lengths,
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
	/// Returns the errors of [`load_on`](Self::load_on), plus `Cancelled`
	/// when the callback aborts the fetch.
	pub fn load_with_progress_on(
		engine: &Runtime,
		config: &Musdb18Config,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read musdb18 index", error))?;
		let rows = crate::core::csv::parse("musdb18", &index)?;
		let tracks = rows.iter().map(|record| record[0].clone()).collect();
		Ok(Self {
			splits: decoded.upload("splits", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			tracks,
			wav_dir: extracted.join("wav"),
			engine: engine.clone(),
		})
	}

	/// Resident `[N]` F32 split indices: 0 = train, 1 = test.
	#[must_use]
	pub fn splits(&self) -> &Matrix {
		&self.splits
	}

	/// Resident `[N]` F32 per-track sample counts for length bucketing.
	#[must_use]
	pub fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Stem names: `mixture`, `drums`, `bass`, `other`, `vocals`.
	#[must_use]
	pub fn stem_names() -> &'static [&'static str] {
		&STEMS
	}

	/// `<split>/<track>` id for `index`, or `out_of_range`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn track_id(&self, index: i64) -> Result<&String> {
		if index < 0 || index as usize >= self.tracks.len() {
			return Err(Error::out_of_range(format!(
				"musdb18 track index {index} out of range 0..{}",
				self.tracks.len()
			)));
		}
		Ok(&self.tracks[index as usize])
	}

	/// Lazily decode the `mixture` stem of track `index` to a `[2, T]`
	/// F32 stereo waveform on the owning engine.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index and the
	/// [`oa::audio::decode_file_on`] errors when the extracted clip is
	/// not stereo WAV.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		self.decode_stem(index, "mixture")
	}

	/// Lazily decode stem `name` (`drums`, `bass`, `other`, `vocals`,
	/// or `mixture`) of track `index` to a `[2, T]` F32 stereo
	/// waveform on the owning engine.
	///
	/// # Errors
	///
	/// Returns `not_found` for an unknown stem name plus the errors of
	/// [`waveform`](Self::waveform).
	pub fn stem(&self, index: i64, name: &str) -> Result<Matrix> {
		if !STEMS.contains(&name) {
			return Err(Error::not_found(format!(
				"musdb18 stem '{name}' is not one of {STEMS:?}"
			)));
		}
		self.decode_stem(index, name)
	}

	/// Shared stem decode behind [`waveform`](Self::waveform) and
	/// [`stem`](Self::stem).
	fn decode_stem(&self, index: i64, name: &str) -> Result<Matrix> {
		let track = self.track_id(index)?;
		let audio = oa::audio::decode_file_on(
			&self.engine,
			self.wav_dir.join(track).join(format!("{name}.wav")),
		)?;
		if audio.sample_rate() != SAMPLE_RATE as u32 || audio.as_matrix().shape()[0] != 2 {
			return Err(Error::data_loss(format!(
				"musdb18 {name} stem of {track} is not {SAMPLE_RATE} Hz stereo WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for Musdb18 {
	fn len(&self) -> i64 {
		i64::try_from(self.tracks.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.waveform(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.get_item(index)?;
		let y = matrix::slice(&self.splits, 0, index, index + 1)?;
		Ok(Sample::new_with_label(x, y))
	}
}

/// Materialize `extracted/index.csv` and
/// `extracted/wav/<split>/<track>/<stem>.wav` from the verified zip.
/// Idempotent: the caller only enters when `index.csv` is absent.
fn extract_archive(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear musdb18 partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create musdb18 wav dir", error))?;
	let zip_path = dir.join(ZIP_MEMBER);

	let mut index = String::new();
	let mut count = 0_usize;
	extract::walk_zip_file(
		&zip_path,
		|_| true,
		|name, data| {
			// <split>/<track>/<stem>.wav
			if !name.ends_with(".wav") {
				return Ok(());
			}
			let mut parts = name.split('/');
			let (Some(split), Some(track), Some(file)) = (parts.next(), parts.next(), parts.next())
			else {
				return Err(Error::data_loss(format!(
					"musdb18 member {name} does not match <split>/<track>/<stem>.wav"
				)));
			};
			if parts.next().is_some() {
				return Err(Error::data_loss(format!(
					"musdb18 member {name} nests deeper than <split>/<track>/<stem>.wav"
				)));
			}
			let split_index = SPLITS
				.iter()
				.position(|candidate| *candidate == split)
				.ok_or_else(|| {
					Error::data_loss(format!("musdb18 member {name} has unknown split '{split}'"))
				})?;
			let stem = file.strip_suffix(".wav").unwrap_or(file);
			if !STEMS.contains(&stem) {
				return Ok(());
			}
			let parsed = wav::parse(data)?;
			if parsed.sample_rate != SAMPLE_RATE as u32
				|| parsed.channels != 2
				|| parsed.bits_per_sample != 16
				|| parsed.format != 1
			{
				return Err(Error::data_loss(format!(
					"musdb18 clip {name} is {} Hz x {} x {}-bit format {}, expected {SAMPLE_RATE} Hz stereo PCM16",
					parsed.sample_rate, parsed.channels, parsed.bits_per_sample, parsed.format
				)));
			}
			let samples = parsed.pcm.len() / 4;
			if stem == "mixture" {
				index.push_str(&format!(
					"\"{}/{}\",{split_index},{samples}\n",
					split,
					track.replace('"', "\"\"")
				));
			}
			let out_dir = staging.join("wav").join(split).join(track);
			std::fs::create_dir_all(&out_dir)
				.map_err(|error| Error::io("create musdb18 track dir", error))?;
			std::fs::write(out_dir.join(file), data)
				.map_err(|error| Error::io("write musdb18 clip", error))?;
			count += 1;
			Ok(())
		},
	)?;
	if count == 0 {
		return Err(Error::data_loss("musdb18 archive carries no stem wavs"));
	}

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write musdb18 index", error))?;
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("rename musdb18 extract", error))?;
	Ok(())
}
