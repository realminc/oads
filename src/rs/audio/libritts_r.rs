//! LibriTTS-R train/dev/test splits as a lazy [`oa::data::Dataset`].
//!
//! `train_clean_100.tar.gz`, `dev_clean.tar.gz`, and
//! `test_clean.tar.gz` are materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `libritts_r/1.0.0`. First load streams each archive twice: once to
//! join `*.normalized.txt` transcripts by utterance id, once to land
//! WAV clips under `extracted/wav/<split>/<speaker>/<chapter>/` and
//! write an `extracted/index.csv` joining each clip to its split,
//! speaker, and sample count. A [`LibrittsRSplit`] filter selects one
//! split; only the `[N]` F32 speaker index, `[N]` length, and
//! `[N, K]` transcript matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, T_i]` F32
//! mono waveform through [`oa::audio`].
//!
//! LibriTTS-R applies Miipher speech restoration to the LibriTTS
//! samples, so the utterance ids, speakers, and transcripts are
//! identical to LibriTTS while the audio is cleaner — the canonical
//! TTS training corpus. Upstream also ships `*.original.txt`
//! sidecars; the index stores the normalized form.

use std::collections::HashMap;
use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "libritts_r.gen.rs"]
mod generated;

pub(crate) use generated::LIBRITTS_R_PACK;
pub use generated::{LibrittsRConfig, LibrittsRSplit};

const PACK_DIR: &str = "libritts_r/1.0.0";
const SAMPLE_RATE: u32 = 24_000;
const SPLITS: [(LibrittsRSplit, &str, &str); 3] = [
	(
		LibrittsRSplit::Train,
		"train-clean-100",
		"train_clean_100.tar.gz",
	),
	(LibrittsRSplit::Dev, "dev-clean", "dev_clean.tar.gz"),
	(LibrittsRSplit::Test, "test-clean", "test_clean.tar.gz"),
];

/// LibriTTS-R: restored 24,000 Hz utterances with transcripts.
///
/// `get_item` lazily decodes a `[1, T_i]` F32 mono waveform at
/// 24,000 Hz; `speaker_ids()` is the resident `[N]` F32 index matrix
/// into [`speakers`](Self::speakers), `lengths()` the `[N]` sample
/// counts, and `transcripts()` the `[N, K]` padded normalized-text
/// byte matrix. `split()` reports the selected split.
pub struct LibrittsR {
	speaker_ids: Matrix,
	lengths: Matrix,
	transcripts: Matrix,
	transcript_lengths: Matrix,
	clips: Vec<(String, String, String)>,
	speakers: Vec<String>,
	split: LibrittsRSplit,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl LibrittsR {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, tar decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &LibrittsRConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &LibrittsRConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&LIBRITTS_R_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archive(&dir, &extracted)?;
		}

		let speakers = read_speakers(&extracted)?;
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read libritts_r index", error))?;
		let rows = crate::core::csv::parse("libritts_r", &index)?;
		let mut max_text = 0_usize;
		let mut count = 0_usize;
		for record in &rows {
			if record.len() != 5 {
				return Err(Error::data_loss(format!(
					"libritts_r index row has {} fields, expected 5",
					record.len()
				)));
			}
			if record[1] == config.split.member_dir() {
				max_text = max_text.max(record[4].len());
				count += 1;
			}
		}
		let mut speaker_ids = Vec::with_capacity(count);
		let mut lengths = Vec::with_capacity(count);
		let mut transcripts = vec![0.0f32; count * max_text];
		let mut transcript_lengths = Vec::with_capacity(count);
		let mut row = 0_usize;
		for record in &rows {
			if record[1] != config.split.member_dir() {
				continue;
			}
			speaker_ids.push(speaker_index(&speakers, &record[2])?);
			lengths.push(record[3].parse::<f32>().map_err(|_| {
				Error::data_loss(format!(
					"libritts_r index row {row} sample count is not numeric"
				))
			})?);
			let bytes = record[4].as_bytes();
			transcript_lengths.push(bytes.len() as f32);
			for (col, &byte) in bytes.iter().enumerate() {
				transcripts[row * max_text + col] = f32::from(byte);
			}
			row += 1;
		}
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "speaker_ids",
					shape: vec![speaker_ids.len()],
					values: speaker_ids,
				},
				MatrixData {
					name: "lengths",
					shape: vec![lengths.len()],
					values: lengths,
				},
				MatrixData {
					name: "transcripts",
					shape: vec![count, max_text],
					values: transcripts,
				},
				MatrixData {
					name: "transcript_lengths",
					shape: vec![transcript_lengths.len()],
					values: transcript_lengths,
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
		config: &LibrittsRConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read libritts_r index", error))?;
		let rows = crate::core::csv::parse("libritts_r", &index)?;
		let clips = rows
			.iter()
			.filter(|record| record[1] == config.split.member_dir())
			.map(|record| (record[0].clone(), record[1].clone(), record[2].clone()))
			.collect();
		let speakers = read_speakers(&extracted)?;
		Ok(Self {
			speaker_ids: decoded.upload("speaker_ids", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			transcripts: decoded.upload("transcripts", engine)?,
			transcript_lengths: decoded.upload("transcript_lengths", engine)?,
			clips,
			speakers,
			split: config.split,
			wav_dir: extracted.join("wav"),
			engine: engine.clone(),
		})
	}

	/// The split these clips were drawn from.
	#[must_use]
	pub const fn split(&self) -> LibrittsRSplit {
		self.split
	}

	/// Sorted speaker ids present in the extracted corpus; speaker
	/// label index `i` names `speakers()[i]`.
	#[must_use]
	pub fn speakers(&self) -> &[String] {
		&self.speakers
	}

	/// Full `[N]` F32 speaker index matrix on the owning engine;
	/// indices into [`speakers`](Self::speakers).
	#[must_use]
	pub const fn speaker_ids(&self) -> &Matrix {
		&self.speaker_ids
	}

	/// Full `[N]` F32 clip sample counts at 24,000 Hz on the owning
	/// engine.
	#[must_use]
	pub const fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Full `[N, K]` F32 padded normalized-transcript byte matrix on
	/// the owning engine.
	#[must_use]
	pub const fn transcripts(&self) -> &Matrix {
		&self.transcripts
	}

	/// Full `[N]` F32 transcript byte lengths on the owning engine.
	#[must_use]
	pub const fn transcript_lengths(&self) -> &Matrix {
		&self.transcript_lengths
	}

	/// Utterance id (`<speaker>_<chapter>_<book>_<n>`), split dir, and
	/// speaker id of row `index`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside the dataset.
	pub fn clip_id(&self, index: i64) -> Result<(&str, &str, &str)> {
		if index < 0 || index >= self.len() {
			return Err(Error::out_of_range(
				"libritts_r index is outside the dataset",
			));
		}
		let (file, split, speaker) = &self.clips[index as usize];
		Ok((file, split, speaker))
	}

	/// Lazily decode clip `index` to a `[1, T_i]` F32 mono waveform on
	/// the owning engine.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index and the
	/// [`oa::audio::decode_file_on`] errors when the extracted clip is
	/// not 24,000 Hz mono PCM.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		let (file, split, speaker) = self.clip_id(index)?;
		// `file` is `<speaker>_<chapter>_<book>_<n>`; the clip lives
		// under `wav/<split>/<speaker>/<chapter>/<file>.wav`.
		let chapter = file
			.split('_')
			.nth(1)
			.ok_or_else(|| Error::internal("libritts_r clip id lacks a chapter"))?;
		let audio = oa::audio::decode_file_on(
			&self.engine,
			self
				.wav_dir
				.join(split)
				.join(speaker)
				.join(chapter)
				.join(format!("{file}.wav")),
		)?;
		if audio.sample_rate() != SAMPLE_RATE || audio.as_matrix().shape()[0] != 1 {
			return Err(Error::data_loss(format!(
				"libritts_r clip {file} is not {SAMPLE_RATE} Hz mono WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for LibrittsR {
	fn len(&self) -> i64 {
		i64::try_from(self.clips.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.waveform(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.get_item(index)?;
		let y = matrix::slice(&self.speaker_ids, 0, index, index + 1)?;
		Ok(Sample::new_with_label(x, y))
	}
}

impl LibrittsRSplit {
	/// `LibriTTS_R/<dir>` archive member directory for this split.
	fn member_dir(self) -> &'static str {
		match self {
			Self::Train => "train-clean-100",
			Self::Dev => "dev-clean",
			Self::Test => "test-clean",
		}
	}
}

/// Speaker id -> index into `speakers`.
fn speaker_index(speakers: &[String], speaker: &str) -> Result<f32> {
	speakers
		.iter()
		.position(|name| name == speaker)
		.map(|index| index as f32)
		.ok_or_else(|| Error::data_loss(format!("libritts_r speaker '{speaker}' is unknown")))
}

/// Read `extracted/speakers.txt` (one id per line, sorted).
fn read_speakers(extracted: &std::path::Path) -> Result<Vec<String>> {
	let data = std::fs::read(extracted.join("speakers.txt"))
		.map_err(|error| Error::io("read libritts_r speaker list", error))?;
	let text = String::from_utf8(data)
		.map_err(|_| Error::data_loss("libritts_r speaker list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Materialize `extracted/index.csv`, `speakers.txt`, and
/// `extracted/wav/<split>/<speaker>/<chapter>/*.wav` from the verified
/// tar.gz members. Idempotent: the caller only enters when
/// `index.csv` is absent.
fn extract_archive(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear libritts_r partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create libritts_r wav dir", error))?;

	let mut index = String::new();
	let mut speakers: Vec<String> = Vec::new();
	for (_, split_dir, member) in SPLITS {
		let tar_path = dir.join(member);

		// First pass: join `*.normalized.txt` bodies by utterance id.
		let mut texts: HashMap<String, String> = HashMap::new();
		extract::walk_tar_gz(&tar_path, |name, data| {
			let Some(stem) = name.strip_suffix(".normalized.txt") else {
				return Ok(());
			};
			let Some(id) = stem.rsplit('/').next() else {
				return Ok(());
			};
			let text = String::from_utf8_lossy(data).trim().to_owned();
			texts.insert(id.to_owned(), text);
			Ok(())
		})?;

		// Second pass: materialize clips and index rows.
		let prefix = format!("LibriTTS_R/{split_dir}/");
		extract::walk_tar_gz(&tar_path, |name, data| {
			let name = name.strip_prefix("./").unwrap_or(name);
			let Some(rest) = name.strip_prefix(prefix.as_str()) else {
				return Ok(());
			};
			if !rest.ends_with(".wav") {
				return Ok(());
			}
			let mut parts = rest.split('/');
			let (Some(speaker), Some(chapter), Some(file)) = (parts.next(), parts.next(), parts.next())
			else {
				return Err(Error::data_loss(format!(
					"libritts_r member {name} does not match <speaker>/<chapter>/<id>.wav"
				)));
			};
			let stem = file.strip_suffix(".wav").unwrap_or(file);
			let view = wav::parse(data)?;
			if view.sample_rate != SAMPLE_RATE || view.channels != 1 || view.bits_per_sample != 16 {
				return Err(Error::data_loss(format!(
					"libritts_r clip {name} is {} Hz x {} x {}-bit, expected {SAMPLE_RATE} Hz mono PCM16",
					view.sample_rate, view.channels, view.bits_per_sample
				)));
			}
			let samples = view.pcm.len() / 2;
			let transcript = texts.get(stem).cloned().unwrap_or_default();
			index.push_str(&format!(
				"{stem},{split_dir},{speaker},{samples},\"{}\"\n",
				transcript.replace('"', "\"\"")
			));
			if !speakers.iter().any(|name| name == speaker) {
				speakers.push(speaker.to_owned());
			}
			let dir = staging
				.join("wav")
				.join(split_dir)
				.join(speaker)
				.join(chapter);
			std::fs::create_dir_all(&dir)
				.map_err(|error| Error::io("create libritts_r chapter dir", error))?;
			std::fs::write(dir.join(file), data)
				.map_err(|error| Error::io("write libritts_r clip", error))?;
			Ok(())
		})?;
	}

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write libritts_r index", error))?;
	speakers.sort_unstable();
	speakers.dedup();
	std::fs::write(staging.join("speakers.txt"), speakers.join("\n"))
		.map_err(|error| Error::io("write libritts_r speaker list", error))?;
	if extracted.exists() {
		std::fs::remove_dir_all(extracted)
			.map_err(|error| Error::io("replace libritts_r extract", error))?;
	}
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("publish libritts_r extract", error))?;
	Ok(())
}
