//! ESC-50 environmental sound classification as a lazy [`oa::data::Dataset`].
//!
//! The pinned GitHub archive (`ESC-50-33c8ce9.zip`) is materialized
//! through [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `esc50/1.0.0`. First load streams the zip to land clips under
//! `extracted/wav/` and writes `extracted/index.csv`
//! (`stem,target,fold,esc10,samples`) joined against
//! `meta/esc50.csv`. Only `[N]` F32 label, fold, esc10 flag, and
//! sample-count matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, T]` F32
//! mono waveform through [`oa::audio`].
//!
//! The corpus carries no official split; `folds()` carries the
//! published 5-fold cross-validation assignment for
//! [`oa::data::Subset`] partitioning. Licensed CC BY-NC 3.0 —
//! non-commercial research use only.

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "esc50.gen.rs"]
mod generated;

pub(crate) use generated::ESC50_PACK;
pub use generated::Esc50Config;

const PACK_DIR: &str = "esc50/1.0.0";
const ZIP_MEMBER: &str = "ESC-50-33c8ce9.zip";
const SAMPLE_RATE: usize = 44100;

/// ESC-50: 2,000 five-second environmental clips, 50 classes x 40,
/// official 5-fold cross-validation.
///
/// `get_item` lazily decodes a `[1, T]` F32 mono waveform at
/// 44.1 kHz; `labels()` is the resident `[N]` F32 class index into
/// [`classes`](Self::classes), `folds()` the published fold
/// assignment 1..=5, `esc10()` the ESC-10 subset flag, and
/// `lengths()` the `[N]` sample counts.
pub struct Esc50 {
	labels: Matrix,
	folds: Matrix,
	esc10: Matrix,
	lengths: Matrix,
	clips: Vec<String>,
	classes: Vec<String>,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl Esc50 {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, zip decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &Esc50Config) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &Esc50Config,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&ESC50_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archive(&dir, &extracted)?;
		}

		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read esc50 index", error))?;
		let rows = crate::core::csv::parse("esc50", &index)?;
		let mut labels = Vec::with_capacity(rows.len());
		let mut folds = Vec::with_capacity(rows.len());
		let mut esc10 = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			if record.len() != 5 {
				return Err(Error::data_loss(format!(
					"esc50 index row {row} has {} fields, expected 5",
					record.len()
				)));
			}
			for (column, out) in [
				(&record[1], &mut labels),
				(&record[2], &mut folds),
				(&record[3], &mut esc10),
				(&record[4], &mut lengths),
			] {
				out.push(
					column
						.parse::<f32>()
						.map_err(|_| Error::data_loss(format!("esc50 index row {row} field is not numeric")))?,
				);
			}
		}
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "labels",
					shape: vec![labels.len()],
					values: labels,
				},
				MatrixData {
					name: "folds",
					shape: vec![folds.len()],
					values: folds,
				},
				MatrixData {
					name: "esc10",
					shape: vec![esc10.len()],
					values: esc10,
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
	/// when the callback aborts a fetch.
	pub fn load_with_progress_on(
		engine: &Runtime,
		config: &Esc50Config,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read esc50 index", error))?;
		let rows = crate::core::csv::parse("esc50", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		Ok(Self {
			labels: decoded.upload("labels", engine)?,
			folds: decoded.upload("folds", engine)?,
			esc10: decoded.upload("esc10", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			clips,
			classes: read_classes(&extracted)?,
			wav_dir: extracted.join("wav"),
			engine: engine.clone(),
		})
	}

	/// Resident `[N]` F32 class indices 0..=49 into [`classes`](Self::classes).
	#[must_use]
	pub fn labels(&self) -> &Matrix {
		&self.labels
	}

	/// Resident `[N]` F32 fold assignments 1..=5 from `meta/esc50.csv`.
	#[must_use]
	pub fn folds(&self) -> &Matrix {
		&self.folds
	}

	/// Resident `[N]` F32 ESC-10 subset flags (1.0 = in the 10-class subset).
	#[must_use]
	pub fn esc10(&self) -> &Matrix {
		&self.esc10
	}

	/// Resident `[N]` F32 per-clip sample counts for length bucketing.
	#[must_use]
	pub fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// The 50 class names ordered by target index.
	#[must_use]
	pub fn classes(&self) -> &[String] {
		&self.classes
	}

	/// `(stem)` clip id for `index`, or `out_of_range`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn clip_id(&self, index: i64) -> Result<&String> {
		if index < 0 || index as usize >= self.clips.len() {
			return Err(Error::out_of_range(format!(
				"esc50 clip index {index} out of range 0..{}",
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
	/// not 44.1 kHz mono WAV.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		let file = self.clip_id(index)?;
		let audio = oa::audio::decode_file_on(&self.engine, self.wav_dir.join(format!("{file}.wav")))?;
		if audio.sample_rate() != SAMPLE_RATE as u32 || audio.as_matrix().shape()[0] != 1 {
			return Err(Error::data_loss(format!(
				"esc50 clip {file} is not {SAMPLE_RATE} Hz mono WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for Esc50 {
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

/// Read `extracted/classes.txt` (one class per line, target order).
fn read_classes(extracted: &std::path::Path) -> Result<Vec<String>> {
	let data = std::fs::read(extracted.join("classes.txt"))
		.map_err(|error| Error::io("read esc50 class list", error))?;
	let text =
		String::from_utf8(data).map_err(|_| Error::data_loss("esc50 class list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Materialize `extracted/index.csv`, `classes.txt`, and
/// `extracted/wav/*.wav` from the verified zip. Idempotent: the
/// caller only enters when `index.csv` is absent.
fn extract_archive(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear esc50 partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create esc50 wav dir", error))?;
	let zip_path = dir.join(ZIP_MEMBER);

	// Pass 1: meta/esc50.csv -> per-clip records and the target->class map.
	let mut meta: Vec<(String, u32, u32, bool)> = Vec::new();
	let mut classes: Vec<String> = vec![String::new(); 50];
	extract::walk_zip_file(
		&zip_path,
		|name| name.ends_with("/meta/esc50.csv"),
		|_, data| {
			let rows = crate::core::csv::parse("esc50 meta", data)?;
			for record in rows.iter().skip(1) {
				if record.len() < 6 {
					return Err(Error::data_loss(format!(
						"esc50 meta row has {} fields, expected >= 6",
						record.len()
					)));
				}
				// filename,fold,target,category,esc10,src_file,take
				let fold = record[1]
					.parse::<u32>()
					.map_err(|_| Error::data_loss("esc50 meta fold is not numeric"))?;
				let target = record[2]
					.parse::<usize>()
					.map_err(|_| Error::data_loss("esc50 meta target is not numeric"))?;
				if target >= classes.len() {
					return Err(Error::data_loss(format!(
						"esc50 meta target {target} out of range 0..50"
					)));
				}
				if classes[target].is_empty() {
					classes[target] = record[3].clone();
				} else if classes[target] != record[3] {
					return Err(Error::data_loss(format!(
						"esc50 meta target {target} names '{}' and '{}' disagree",
						classes[target], record[3]
					)));
				}
				let stem = record[0]
					.strip_suffix(".wav")
					.unwrap_or(&record[0])
					.to_owned();
				meta.push((stem, fold, target as u32, record[4] == "True"));
			}
			Ok(())
		},
	)?;
	if meta.len() != 2000 {
		return Err(Error::data_loss(format!(
			"esc50 meta has {} rows, expected 2000",
			meta.len()
		)));
	}
	for (index, name) in classes.iter().enumerate() {
		if name.is_empty() {
			return Err(Error::data_loss(format!(
				"esc50 target {index} has no class name"
			)));
		}
	}
	meta.sort_by(|a, b| a.0.cmp(&b.0));

	// Pass 2: audio/*.wav -> extracted/wav/, joined to the meta order.
	let mut index = String::new();
	let mut seen = vec![false; meta.len()];
	extract::walk_zip_file(
		&zip_path,
		|name| name.ends_with(".wav") && name.contains("/audio/"),
		|name, data| {
			let file = name.rsplit('/').next().unwrap_or(name);
			let stem = file.strip_suffix(".wav").unwrap_or(file);
			let Some(row) = meta.iter().position(|record| record.0 == stem) else {
				return Err(Error::data_loss(format!(
					"esc50 clip {stem} is missing from meta csv"
				)));
			};
			let parsed = wav::parse(data)?;
			if parsed.sample_rate != SAMPLE_RATE as u32
				|| parsed.channels != 1
				|| parsed.bits_per_sample != 16
			{
				return Err(Error::data_loss(format!(
					"esc50 clip {name} is {} Hz x {} x {}-bit, expected {SAMPLE_RATE} Hz mono PCM16",
					parsed.sample_rate, parsed.channels, parsed.bits_per_sample
				)));
			}
			let (_, fold, target, esc10) = &meta[row];
			let samples = parsed.pcm.len() / 2;
			index.push_str(&format!(
				"{stem},{target},{fold},{},{samples}\n",
				u8::from(*esc10)
			));
			seen[row] = true;
			std::fs::write(staging.join("wav").join(file), data)
				.map_err(|error| Error::io("write esc50 clip", error))?;
			Ok(())
		},
	)?;
	if !seen.iter().all(|hit| *hit) {
		return Err(Error::data_loss(format!(
			"esc50 archive carries {} clips, expected 2000",
			seen.iter().filter(|hit| **hit).count()
		)));
	}

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write esc50 index", error))?;
	std::fs::write(
		staging.join("classes.txt"),
		format!("{}\n", classes.join("\n")),
	)
	.map_err(|error| Error::io("write esc50 class list", error))?;
	std::fs::rename(&staging, extracted).map_err(|error| Error::io("rename esc50 extract", error))?;
	Ok(())
}
