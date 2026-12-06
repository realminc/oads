//! FLEURS en_us splits as a lazy [`oa::data::Dataset`].
//!
//! `en_us.tar.gz` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `fleurs/1.0.0`. First load streams the archive twice: once to parse
//! the `en_us/<split>.tsv` manifests into per-utterance transcript and
//! speaker/gender tables keyed by filename, once to land WAV clips
//! under `extracted/wav/<split>/` and write an `extracted/index.csv`
//! joining each clip to its split, speaker, gender, and sample count.
//! A [`FleursSplit`] filter selects one split; only the `[N]` F32
//! speaker index, `[N]` gender flags, `[N]` lengths, and `[N, K]`
//! transcript matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, T_i]` F32
//! mono waveform through [`oa::audio`].
//!
//! FLEURS rows carry `speaker\tfile\traw\tnormalized\tchars\tsamples
//! \tgender` in a headerless TSV; the index stores the normalized
//! transcription, which is the canonical ASR training target.

use std::collections::HashMap;
use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "fleurs.gen.rs"]
mod generated;

pub(crate) use generated::FLEURS_PACK;
pub use generated::{FleursConfig, FleursSplit};

const PACK_DIR: &str = "fleurs/1.0.0";
const SAMPLE_RATE: u32 = 16_000;

/// FLEURS en_us: read-aloud speech with normalized transcripts.
///
/// `get_item` lazily decodes a `[1, T_i]` F32 mono waveform at
/// 16,000 Hz; `speaker_ids()` is the resident `[N]` F32 index matrix
/// into [`speakers`](Self::speakers), `genders()` the `[N]` F32 flag
/// matrix (0 = male, 1 = female), `lengths()` the `[N]` sample counts,
/// and `transcripts()` the `[N, K]` padded normalized-text byte
/// matrix. `split()` reports the selected split.
pub struct Fleurs {
	speaker_ids: Matrix,
	genders: Matrix,
	lengths: Matrix,
	transcripts: Matrix,
	transcript_lengths: Matrix,
	clips: Vec<(String, String)>,
	speakers: Vec<String>,
	split: FleursSplit,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl Fleurs {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, tar decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &FleursConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &FleursConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&FLEURS_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archive(&dir, &extracted)?;
		}

		let speakers = read_speakers(&extracted)?;
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read fleurs index", error))?;
		let rows = crate::core::csv::parse("fleurs", &index)?;
		let mut max_text = 0_usize;
		let mut count = 0_usize;
		for record in &rows {
			if record.len() != 6 {
				return Err(Error::data_loss(format!(
					"fleurs index row has {} fields, expected 6",
					record.len()
				)));
			}
			if record[1] == config.split.dir() {
				max_text = max_text.max(record[5].len());
				count += 1;
			}
		}
		let mut speaker_ids = Vec::with_capacity(count);
		let mut genders = Vec::with_capacity(count);
		let mut lengths = Vec::with_capacity(count);
		let mut transcripts = vec![0.0f32; count * max_text];
		let mut transcript_lengths = Vec::with_capacity(count);
		let mut row = 0_usize;
		for record in &rows {
			if record[1] != config.split.dir() {
				continue;
			}
			speaker_ids.push(speaker_index(&speakers, &record[2])?);
			genders.push(record[4].parse::<f32>().map_err(|_| {
				Error::data_loss(format!("fleurs index row {row} gender flag is not numeric"))
			})?);
			lengths.push(record[3].parse::<f32>().map_err(|_| {
				Error::data_loss(format!(
					"fleurs index row {row} sample count is not numeric"
				))
			})?);
			let bytes = record[5].as_bytes();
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
					name: "genders",
					shape: vec![genders.len()],
					values: genders,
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
		config: &FleursConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read fleurs index", error))?;
		let rows = crate::core::csv::parse("fleurs", &index)?;
		let clips = rows
			.iter()
			.filter(|record| record[1] == config.split.dir())
			.map(|record| (record[0].clone(), record[1].clone()))
			.collect();
		let speakers = read_speakers(&extracted)?;
		Ok(Self {
			speaker_ids: decoded.upload("speaker_ids", engine)?,
			genders: decoded.upload("genders", engine)?,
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
	pub const fn split(&self) -> FleursSplit {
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

	/// Full `[N]` F32 gender flag matrix on the owning engine
	/// (0 = male, 1 = female).
	#[must_use]
	pub const fn genders(&self) -> &Matrix {
		&self.genders
	}

	/// Full `[N]` F32 clip sample counts at 16,000 Hz on the owning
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

	/// Utterance file stem and split dir of row `index`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside the dataset.
	pub fn clip_id(&self, index: i64) -> Result<(&str, &str)> {
		if index < 0 || index >= self.len() {
			return Err(Error::out_of_range("fleurs index is outside the dataset"));
		}
		let (file, split) = &self.clips[index as usize];
		Ok((file, split))
	}

	/// Lazily decode clip `index` to a `[1, T_i]` F32 mono waveform on
	/// the owning engine.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index and the
	/// [`oa::audio::decode_file_on`] errors when the extracted clip is
	/// not 16,000 Hz mono WAV.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		let (file, split) = self.clip_id(index)?;
		let audio = oa::audio::decode_file_on(
			&self.engine,
			self.wav_dir.join(split).join(format!("{file}.wav")),
		)?;
		if audio.sample_rate() != SAMPLE_RATE || audio.as_matrix().shape()[0] != 1 {
			return Err(Error::data_loss(format!(
				"fleurs clip {file} is not {SAMPLE_RATE} Hz mono WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for Fleurs {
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

impl FleursSplit {
	/// `audio/<dir>` and `<dir>.tsv` member directory for this split.
	fn dir(self) -> &'static str {
		match self {
			Self::Train => "train",
			Self::Dev => "dev",
			Self::Test => "test",
		}
	}
}

/// Speaker id -> index into `speakers`.
fn speaker_index(speakers: &[String], speaker: &str) -> Result<f32> {
	speakers
		.iter()
		.position(|name| name == speaker)
		.map(|index| index as f32)
		.ok_or_else(|| Error::data_loss(format!("fleurs speaker '{speaker}' is unknown")))
}

/// Read `extracted/speakers.txt` (one id per line, sorted).
fn read_speakers(extracted: &std::path::Path) -> Result<Vec<String>> {
	let data = std::fs::read(extracted.join("speakers.txt"))
		.map_err(|error| Error::io("read fleurs speaker list", error))?;
	let text = String::from_utf8(data)
		.map_err(|_| Error::data_loss("fleurs speaker list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Parsed manifest row: speaker, filename stem, normalized text,
/// upstream sample count, gender flag (0 = male, 1 = female).
type ManifestRow = (String, String, String, u64, u8);

/// Parse one `en_us/<split>.tsv` member into manifest rows keyed by
/// filename stem.
fn parse_tsv(data: &[u8], split: &str) -> Result<HashMap<String, ManifestRow>> {
	let text = String::from_utf8_lossy(data);
	let mut rows = HashMap::new();
	for (line_no, line) in text.lines().enumerate() {
		if line.trim().is_empty() {
			continue;
		}
		let fields: Vec<&str> = line.split('\t').collect();
		if fields.len() < 7 {
			return Err(Error::data_loss(format!(
				"fleurs {split}.tsv line {line_no} has {} fields, expected 7",
				fields.len()
			)));
		}
		let file = fields[1]
			.strip_suffix(".wav")
			.unwrap_or(fields[1])
			.to_owned();
		let samples = fields[5].parse::<u64>().map_err(|_| {
			Error::data_loss(format!(
				"fleurs {split}.tsv line {line_no} sample count is not numeric"
			))
		})?;
		let gender = match fields[6] {
			"MALE" => 0_u8,
			"FEMALE" => 1_u8,
			other => {
				return Err(Error::data_loss(format!(
					"fleurs {split}.tsv line {line_no} gender '{other}' is unknown"
				)));
			}
		};
		rows.insert(
			file.clone(),
			(
				fields[0].to_owned(),
				file,
				fields[3].to_owned(),
				samples,
				gender,
			),
		);
	}
	Ok(rows)
}

/// Materialize `extracted/index.csv`, `speakers.txt`, and
/// `extracted/wav/<split>/*.wav` from the verified tar.gz. Idempotent:
/// the caller only enters when `index.csv` is absent.
fn extract_archive(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear fleurs partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create fleurs wav dir", error))?;
	let tar_path = dir.join("en_us.tar.gz");

	// First pass: parse the three split manifests.
	let mut manifests: HashMap<String, HashMap<String, ManifestRow>> = HashMap::new();
	extract::walk_tar_gz(&tar_path, |name, data| {
		let name = name.strip_prefix("./").unwrap_or(name);
		let Some(rest) = name.strip_prefix("en_us/") else {
			return Ok(());
		};
		for split in ["train", "dev", "test"] {
			if rest == format!("{split}.tsv") {
				manifests.insert(split.to_owned(), parse_tsv(data, split)?);
			}
		}
		Ok(())
	})?;
	if manifests.len() != 3 {
		return Err(Error::data_loss(format!(
			"fleurs archive has {} split manifests, expected 3",
			manifests.len()
		)));
	}

	// Second pass: materialize clips and index rows.
	let mut index = String::new();
	let mut speakers: Vec<String> = Vec::new();
	extract::walk_tar_gz(&tar_path, |name, data| {
		let name = name.strip_prefix("./").unwrap_or(name);
		let Some(rest) = name.strip_prefix("en_us/audio/") else {
			return Ok(());
		};
		let (split, file) = rest
			.split_once('/')
			.ok_or_else(|| Error::data_loss(format!("fleurs member {name} lacks a split directory")))?;
		if !file.ends_with(".wav") {
			return Ok(());
		}
		let stem = file.strip_suffix(".wav").unwrap_or(file);
		let view = wav::parse(data)?;
		let bytes_per_sample = usize::from(view.bits_per_sample / 8);
		let pcm = (view.format == 1 && view.bits_per_sample == 16)
			|| (view.format == 3 && view.bits_per_sample == 32);
		if view.sample_rate != SAMPLE_RATE || view.channels != 1 || !pcm {
			return Err(Error::data_loss(format!(
				"fleurs clip {name} is format {} {} Hz x {} x {}-bit, expected {SAMPLE_RATE} Hz mono PCM16/float32",
				view.format, view.sample_rate, view.channels, view.bits_per_sample
			)));
		}
		let Some(manifest) = manifests.get(split) else {
			return Ok(());
		};
		let Some((speaker, _, text, upstream_samples, gender)) = manifest.get(stem) else {
			return Err(Error::data_loss(format!(
				"fleurs clip {name} has no manifest row"
			)));
		};
		let samples = view.pcm.len() / bytes_per_sample;
		if samples as u64 != *upstream_samples {
			return Err(Error::data_loss(format!(
				"fleurs clip {name} has {samples} samples, manifest says {upstream_samples}"
			)));
		}
		index.push_str(&format!(
			"{stem},{split},{speaker},{samples},{gender},\"{}\"\n",
			text.replace('"', "\"\"")
		));
		if !speakers.iter().any(|name| name == speaker) {
			speakers.push(speaker.clone());
		}
		let dir = staging.join("wav").join(split);
		std::fs::create_dir_all(&dir).map_err(|error| Error::io("create fleurs split dir", error))?;
		std::fs::write(dir.join(file), data).map_err(|error| Error::io("write fleurs clip", error))?;
		Ok(())
	})?;

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write fleurs index", error))?;
	speakers.sort_unstable();
	speakers.dedup();
	std::fs::write(staging.join("speakers.txt"), speakers.join("\n"))
		.map_err(|error| Error::io("write fleurs speaker list", error))?;
	if extracted.exists() {
		std::fs::remove_dir_all(extracted)
			.map_err(|error| Error::io("replace fleurs extract", error))?;
	}
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("publish fleurs extract", error))?;
	Ok(())
}
