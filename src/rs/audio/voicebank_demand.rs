//! VoiceBank+DEMAND paired noisy/clean speech as a lazy
//! [`oa::data::Dataset`].
//!
//! The four Edinburgh DataShare zips are materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `voicebank_demand/1.0.0`. First load streams each archive to land
//! clips under `extracted/{clean,noisy}/{train,test}/` and writes
//! `extracted/index.csv` (`stem,split,speaker,length`) plus
//! `speakers.txt` in index order. Only `[N]` F32 split, speaker, and
//! sample-count matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one noisy `[1, T]`
//! F32 mono waveform through [`oa::audio`]; `get_sample` pairs it with
//! the aligned clean clip.
//!
//! Upstream splits are speaker-disjoint by construction: `splits()`
//! carries 0 for the 28-speaker train set and 1 for the 2-speaker
//! test set. Licensed CC BY 4.0.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use oa::data::{Dataset, Sample};
use oa::matrix::Matrix;
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "voicebank_demand.gen.rs"]
mod generated;

pub(crate) use generated::VOICEBANK_DEMAND_PACK;
pub use generated::{SAMPLE_RATE, VoicebankDemandConfig};

const PACK_DIR: &str = "voicebank_demand/1.0.0";

/// VoiceBank+DEMAND: 11,572 paired noisy/clean train utterances
/// (28 speakers) and 824 test utterances (2 speakers) at 48 kHz.
///
/// `get_item` lazily decodes the noisy `[1, T]` F32 mono waveform at
/// [`SAMPLE_RATE`] Hz and `get_sample` pairs it with the aligned clean
/// clip; `splits()` is the resident `[N]` F32 upstream membership
/// (0 = train, 1 = test), `speakers()` the `[N]` speaker index into
/// [`speaker_names`](Self::speaker_names), and `lengths()` the `[N]`
/// sample counts.
pub struct VoicebankDemand {
	splits: Matrix,
	speakers: Matrix,
	lengths: Matrix,
	clips: Vec<String>,
	speaker_names: Vec<String>,
	clean_dir: PathBuf,
	noisy_dir: PathBuf,
	engine: Runtime,
}

impl VoicebankDemand {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, zip decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &VoicebankDemandConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &VoicebankDemandConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&VOICEBANK_DEMAND_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archives(&dir, &extracted)?;
		}

		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read voicebank_demand index", error))?;
		let rows = crate::core::csv::parse("voicebank_demand", &index)?;
		let mut splits = Vec::with_capacity(rows.len());
		let mut speakers = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			if record.len() != 4 {
				return Err(Error::data_loss(format!(
					"voicebank_demand index row {row} has {} fields, expected 4",
					record.len()
				)));
			}
			for (column, out) in [
				(&record[1], &mut splits),
				(&record[2], &mut speakers),
				(&record[3], &mut lengths),
			] {
				out.push(column.parse::<f32>().map_err(|_| {
					Error::data_loss(format!(
						"voicebank_demand index row {row} field is not numeric"
					))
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
					name: "speakers",
					shape: vec![speakers.len()],
					values: speakers,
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
	/// when `progress` aborts the fetch.
	pub fn load_with_progress_on(
		engine: &Runtime,
		config: &VoicebankDemandConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read voicebank_demand index", error))?;
		let rows = crate::core::csv::parse("voicebank_demand", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		Ok(Self {
			splits: decoded.upload("splits", engine)?,
			speakers: decoded.upload("speakers", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			clips,
			speaker_names: read_speakers(&extracted)?,
			clean_dir: extracted.join("clean"),
			noisy_dir: extracted.join("noisy"),
			engine: engine.clone(),
		})
	}

	/// Resident `[N]` F32 upstream split membership (0 = train, 1 = test).
	#[must_use]
	pub fn splits(&self) -> &Matrix {
		&self.splits
	}

	/// Resident `[N]` F32 speaker indices into
	/// [`speaker_names`](Self::speaker_names).
	#[must_use]
	pub fn speakers(&self) -> &Matrix {
		&self.speakers
	}

	/// Resident `[N]` F32 per-clip sample counts for length bucketing.
	#[must_use]
	pub fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Speaker ids (`p226`-style) ordered by speaker index.
	#[must_use]
	pub fn speaker_names(&self) -> &[String] {
		&self.speaker_names
	}

	/// `<train|test>/<stem>` clip id for `index`, or `out_of_range`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn clip_id(&self, index: i64) -> Result<&String> {
		if index < 0 || index as usize >= self.clips.len() {
			return Err(Error::out_of_range(format!(
				"voicebank_demand clip index {index} out of range 0..{}",
				self.clips.len()
			)));
		}
		Ok(&self.clips[index as usize])
	}

	/// Lazily decode the noisy half of pair `index` to a `[1, T]` F32
	/// mono waveform on the owning engine.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index and the
	/// [`oa::audio::decode_file_on`] errors when the extracted clip is
	/// not 48 kHz mono WAV.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		self.decode_clip(&self.noisy_dir.clone(), index)
	}

	/// Lazily decode the clean half of pair `index` to a `[1, T]` F32
	/// mono waveform on the owning engine.
	///
	/// # Errors
	///
	/// Returns the errors of [`waveform`](Self::waveform).
	pub fn clean_waveform(&self, index: i64) -> Result<Matrix> {
		self.decode_clip(&self.clean_dir.clone(), index)
	}

	fn decode_clip(&self, dir: &Path, index: i64) -> Result<Matrix> {
		let file = self.clip_id(index)?;
		let audio = oa::audio::decode_file_on(&self.engine, dir.join(format!("{file}.wav")))?;
		if audio.sample_rate() != SAMPLE_RATE as u32 || audio.as_matrix().shape()[0] != 1 {
			return Err(Error::data_loss(format!(
				"voicebank_demand clip {file} is not {SAMPLE_RATE} Hz mono WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for VoicebankDemand {
	fn len(&self) -> i64 {
		i64::try_from(self.clips.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.waveform(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.waveform(index)?;
		let y = self.clean_waveform(index)?;
		Ok(Sample::new_with_label(x, y))
	}
}

/// Read `extracted/speakers.txt` (one id per line, index order).
fn read_speakers(extracted: &std::path::Path) -> Result<Vec<String>> {
	let data = std::fs::read(extracted.join("speakers.txt"))
		.map_err(|error| Error::io("read voicebank_demand speaker list", error))?;
	let text = String::from_utf8(data)
		.map_err(|_| Error::data_loss("voicebank_demand speaker list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Materialize `extracted/index.csv`, `speakers.txt`, and
/// `extracted/{clean,noisy}/{train,test}/*.wav` from the four verified
/// zips. Idempotent: the caller only enters when `index.csv` is absent.
fn extract_archives(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear voicebank_demand partial extract", error))?;
	}
	for half in ["clean", "noisy"] {
		for split in ["train", "test"] {
			std::fs::create_dir_all(staging.join(half).join(split))
				.map_err(|error| Error::io("create voicebank_demand split dir", error))?;
		}
	}

	// Each (zip, condition, split) triple lands its clips and returns
	// the (stem, speaker, samples) rows it contributed.
	let mut clean_rows: HashSet<String> = HashSet::new();
	let mut index = String::new();
	let mut speakers: Vec<String> = Vec::new();
	for (zip, half, split, split_id) in [
		("noisy_trainset_28spk_wav.zip", "noisy", "train", 0),
		("noisy_testset_wav.zip", "noisy", "test", 1),
		("clean_trainset_28spk_wav.zip", "clean", "train", 0),
		("clean_testset_wav.zip", "clean", "test", 1),
	] {
		let mut rows = 0_usize;
		extract::walk_zip_file(
			&dir.join(zip),
			|name| name.ends_with(".wav"),
			|name, data| {
				let file = name.rsplit('/').next().unwrap_or(name);
				let stem = file.strip_suffix(".wav").unwrap_or(file);
				let speaker = stem.split('_').next().unwrap_or(stem);
				let parsed = wav::parse(data)?;
				if parsed.sample_rate != SAMPLE_RATE as u32
					|| parsed.channels != 1
					|| parsed.bits_per_sample != 16
				{
					return Err(Error::data_loss(format!(
						"voicebank_demand clip {name} is {} Hz x {} x {}-bit, expected {SAMPLE_RATE} Hz mono PCM16",
						parsed.sample_rate, parsed.channels, parsed.bits_per_sample
					)));
				}
				let samples = parsed.pcm.len() / 2;
				std::fs::write(staging.join(half).join(split).join(file), data)
					.map_err(|error| Error::io("write voicebank_demand clip", error))?;
				if half == "noisy" {
					let speaker_index = match speakers.iter().position(|name| name == speaker) {
						Some(index) => index,
						None => {
							speakers.push(speaker.to_owned());
							speakers.len() - 1
						}
					};
					index.push_str(&format!(
						"{split}/{stem},{split_id},{speaker_index},{samples}\n"
					));
				} else {
					clean_rows.insert(format!("{split}/{stem}"));
				}
				rows += 1;
				Ok(())
			},
		)?;
		if rows == 0 {
			return Err(Error::data_loss(format!(
				"voicebank_demand member {zip} carries no wav clips"
			)));
		}
	}

	// Every noisy clip must pair with a clean clip of the same stem.
	let mut missing = 0_usize;
	for line in index.lines() {
		let id = line.split(',').next().unwrap_or_default();
		if !clean_rows.contains(id) {
			missing += 1;
		}
	}
	if missing != 0 {
		return Err(Error::data_loss(format!(
			"voicebank_demand has {missing} noisy clips without a clean pair"
		)));
	}

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write voicebank_demand index", error))?;
	std::fs::write(staging.join("speakers.txt"), speakers.join("\n"))
		.map_err(|error| Error::io("write voicebank_demand speaker list", error))?;
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("rename voicebank_demand extract", error))?;
	Ok(())
}
