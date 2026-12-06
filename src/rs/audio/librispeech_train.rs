//! LibriSpeech `train-clean-360` as a lazy [`oa::data::Dataset`].
//!
//! `train-clean-360.tar.gz` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `librispeech_train/1.0.0`. First load streams the archive twice: once to
//! join `*.trans.txt` transcripts by utterance id, once to land FLAC
//! clips under `extracted/flac/<speaker>/<chapter>/` and write an
//! `extracted/index.csv` joining each clip to its speaker and sample
//! count. Only the `[N]` F32 speaker index, `[N]` length, and
//! `[N, K]` transcript matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, T_i]` F32
//! mono waveform through [`oa::audio`].

use std::collections::HashMap;
use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, flac};

#[path = "librispeech_train.gen.rs"]
mod generated;

pub(crate) use generated::LIBRISPEECH_TRAIN_PACK;
pub use generated::{LibrispeechTrainConfig, SAMPLE_RATE};

const PACK_DIR: &str = "librispeech_train/1.0.0";

/// LibriSpeech `train-clean-360`: 104,014 utterances from 921 speakers.
///
/// `get_item` lazily decodes a `[1, T_i]` F32 mono waveform at
/// [`SAMPLE_RATE`] Hz; `speaker_ids()` is the resident `[N]` F32 index
/// matrix into [`speakers`](Self::speakers), `lengths()` the `[N]`
/// sample counts, and `transcripts()` the `[N, K]` padded transcript
/// byte matrix.
pub struct LibrispeechTrain {
	speaker_ids: Matrix,
	lengths: Matrix,
	transcripts: Matrix,
	transcript_lengths: Matrix,
	clips: Vec<(String, String)>,
	speakers: Vec<String>,
	flac_dir: PathBuf,
	engine: Runtime,
}

impl LibrispeechTrain {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, tar decode errors, FLAC
	/// metadata errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &LibrispeechTrainConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &LibrispeechTrainConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&LIBRISPEECH_TRAIN_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archive(&dir, &extracted)?;
		}

		let speakers = read_speakers(&extracted)?;
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read librispeech_train index", error))?;
		let rows = crate::core::csv::parse("librispeech_train", &index)?;
		let mut max_text = 0_usize;
		for record in &rows {
			if record.len() != 4 {
				return Err(Error::data_loss(format!(
					"librispeech_train index row has {} fields, expected 4",
					record.len()
				)));
			}
			max_text = max_text.max(record[3].len());
		}
		let mut speaker_ids = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		let mut transcripts = vec![0.0f32; rows.len() * max_text];
		let mut transcript_lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			speaker_ids.push(speaker_index(&speakers, &record[1])?);
			lengths.push(record[2].parse::<f32>().map_err(|_| {
				Error::data_loss(format!(
					"librispeech_train index row {row} sample count is not numeric"
				))
			})?);
			let bytes = record[3].as_bytes();
			transcript_lengths.push(bytes.len() as f32);
			for (col, &byte) in bytes.iter().enumerate() {
				transcripts[row * max_text + col] = f32::from(byte);
			}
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
					shape: vec![rows.len(), max_text],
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
		config: &LibrispeechTrainConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read librispeech_train index", error))?;
		let rows = crate::core::csv::parse("librispeech_train", &index)?;
		let clips = rows
			.iter()
			.map(|record| (record[0].clone(), record[1].clone()))
			.collect();
		let speakers = read_speakers(&extracted)?;
		Ok(Self {
			speaker_ids: decoded.upload("speaker_ids", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			transcripts: decoded.upload("transcripts", engine)?,
			transcript_lengths: decoded.upload("transcript_lengths", engine)?,
			clips,
			speakers,
			flac_dir: extracted.join("flac"),
			engine: engine.clone(),
		})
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

	/// Full `[N]` F32 clip sample counts at [`SAMPLE_RATE`] on the
	/// owning engine.
	#[must_use]
	pub const fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Full `[N, K]` F32 padded transcript byte matrix on the owning
	/// engine.
	#[must_use]
	pub const fn transcripts(&self) -> &Matrix {
		&self.transcripts
	}

	/// Full `[N]` F32 transcript byte lengths on the owning engine.
	#[must_use]
	pub const fn transcript_lengths(&self) -> &Matrix {
		&self.transcript_lengths
	}

	/// Utterance id (`<speaker>-<chapter>-<n>`) and speaker id of row
	/// `index`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside the dataset.
	pub fn clip_id(&self, index: i64) -> Result<(&str, &str)> {
		if index < 0 || index >= self.len() {
			return Err(Error::out_of_range(
				"librispeech_train index is outside the dataset",
			));
		}
		let (file, speaker) = &self.clips[index as usize];
		Ok((file, speaker))
	}

	/// Lazily decode clip `index` to a `[1, T_i]` F32 mono waveform on
	/// the owning engine.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index and the
	/// [`oa::audio::decode_file_on`] errors when the extracted clip is
	/// not [`SAMPLE_RATE`] Hz mono FLAC.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		let (file, speaker) = self.clip_id(index)?;
		// `file` is `<speaker>-<chapter>-<n>`; the clip lives under
		// `flac/<speaker>/<chapter>/<file>.flac`.
		let chapter = file[speaker.len() + 1..]
			.split('-')
			.next()
			.ok_or_else(|| Error::internal("librispeech_train clip id lacks a chapter"))?;
		let audio = oa::audio::decode_file_on(
			&self.engine,
			self
				.flac_dir
				.join(speaker)
				.join(chapter)
				.join(format!("{file}.flac")),
		)?;
		if audio.sample_rate() != SAMPLE_RATE as u32 || audio.as_matrix().shape()[0] != 1 {
			return Err(Error::data_loss(format!(
				"librispeech_train clip {file} is not {SAMPLE_RATE} Hz mono FLAC"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for LibrispeechTrain {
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

/// Speaker id -> index into `speakers`.
fn speaker_index(speakers: &[String], speaker: &str) -> Result<f32> {
	speakers
		.iter()
		.position(|name| name == speaker)
		.map(|index| index as f32)
		.ok_or_else(|| Error::data_loss(format!("librispeech_train speaker '{speaker}' is unknown")))
}

/// Read `extracted/speakers.txt` (one id per line, sorted).
fn read_speakers(extracted: &std::path::Path) -> Result<Vec<String>> {
	let data = std::fs::read(extracted.join("speakers.txt"))
		.map_err(|error| Error::io("read librispeech_train speaker list", error))?;
	let text = String::from_utf8(data)
		.map_err(|_| Error::data_loss("librispeech_train speaker list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Materialize `extracted/index.csv`, `speakers.txt`, and
/// `extracted/flac/<speaker>/<chapter>/*.flac` from the verified
/// tar.gz. Idempotent: the caller only enters when `index.csv` is
/// absent.
fn extract_archive(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear librispeech_train partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("flac"))
		.map_err(|error| Error::io("create librispeech_train flac dir", error))?;
	let tar_path = dir.join("train-clean-360.tar.gz");

	// First pass: join `*.trans.txt` rows (`<id> <text>`) by utterance id.
	let mut texts: HashMap<String, String> = HashMap::new();
	extract::walk_tar_gz(&tar_path, |name, data| {
		if !name.ends_with(".trans.txt") {
			return Ok(());
		}
		for line in String::from_utf8_lossy(data).lines() {
			if let Some((id, text)) = line.split_once(' ') {
				texts.insert(id.to_owned(), text.trim().to_owned());
			}
		}
		Ok(())
	})?;

	// Second pass: materialize clips and index rows.
	let mut index = String::new();
	let mut speakers: Vec<String> = Vec::new();
	extract::walk_tar_gz(&tar_path, |name, data| {
		let Some(rest) = name.strip_prefix("LibriSpeech/train-clean-360/") else {
			return Ok(());
		};
		if !rest.ends_with(".flac") {
			return Ok(());
		}
		let mut parts = rest.split('/');
		let (Some(speaker), Some(chapter), Some(file)) = (parts.next(), parts.next(), parts.next())
		else {
			return Err(Error::data_loss(format!(
				"librispeech_train member {name} does not match <speaker>/<chapter>/<id>.flac"
			)));
		};
		let stem = file.strip_suffix(".flac").unwrap_or(file);
		let (rate, channels, samples) = flac::streaminfo("librispeech_train", data)?;
		if rate != SAMPLE_RATE as u32 || channels != 1 {
			return Err(Error::data_loss(format!(
				"librispeech_train clip {name} is {rate} Hz x {channels}, expected {SAMPLE_RATE} Hz mono"
			)));
		}
		let transcript = texts.get(stem).cloned().unwrap_or_default();
		index.push_str(&format!(
			"{stem},{speaker},{samples},\"{}\"\n",
			transcript.replace('"', "\"\"")
		));
		if !speakers.iter().any(|name| name == speaker) {
			speakers.push(speaker.to_owned());
		}
		let dir = staging.join("flac").join(speaker).join(chapter);
		std::fs::create_dir_all(&dir)
			.map_err(|error| Error::io("create librispeech_train chapter dir", error))?;
		std::fs::write(dir.join(file), data)
			.map_err(|error| Error::io("write librispeech_train clip", error))?;
		Ok(())
	})?;

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write librispeech_train index", error))?;
	speakers.sort_unstable();
	speakers.dedup();
	std::fs::write(staging.join("speakers.txt"), speakers.join("\n"))
		.map_err(|error| Error::io("write librispeech_train speaker list", error))?;
	if extracted.exists() {
		std::fs::remove_dir_all(extracted)
			.map_err(|error| Error::io("replace librispeech_train extract", error))?;
	}
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("publish librispeech_train extract", error))?;
	Ok(())
}
