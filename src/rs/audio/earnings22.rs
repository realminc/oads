//! Earnings-22 accented-English earnings calls as a lazy
//! [`oa::data::Dataset`].
//!
//! The pack pins 252 flat members of `revdotcom/speech-datasets`
//! @`c05ab6fd` — 125 mono MP3 calls plus their `*.nlp` token
//! transcripts, `metadata.csv`, and `LICENSE.md` — under
//! `earnings22/1.0.0`. Members are usable in place; first load writes
//! `extracted/index.csv`, `dialects.txt`, and `countries.txt` by
//! joining `metadata.csv` with the reconstructed `*.nlp` text. Only
//! the `[N]` F32 dialect index, `[N]` country index, `[N]` durations,
//! `[N]` native sample rates, `[N]` eval-subset flags, `[N]` speaker
//! counts, and `[N, K]` transcript matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[C_i, T_i]` F32
//! waveform (mono or joint stereo — `channels()` records which) at
//! the file's native rate through [`oa::audio`].
//!
//! Sample rates are heterogeneous across calls (16,000–24,000 Hz in
//! the upstream metadata); `sample_rates()` carries each file's rate
//! and `waveform` returns native-rate samples — resampling is a
//! downstream concern. `*.nlp` rows carry
//! `token|speaker|ts|endTs|punctuation|prepunctuation|case|tags`
//! behind one header line; `ts`/`endTs` may be empty or non-numeric.
//! The index stores the reconstructed spoken text (pre-punctuation +
//! cased token + punctuation), which is the canonical ASR training
//! target. MP3 members live behind Git LFS and fetch through
//! `media.githubusercontent.com` at the pinned commit.

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};

#[path = "earnings22.gen.rs"]
mod generated;

pub(crate) use generated::EARNINGS22_PACK;
pub use generated::Earnings22Config;

const PACK_DIR: &str = "earnings22/1.0.0";

/// One word-timestamped `.nlp` transcript token.
///
/// `start`/`end` are seconds into the owning call; `None` marks rows
/// whose upstream `ts`/`endTs` fields were empty or non-numeric.
#[derive(Clone, Debug)]
pub struct TranscriptToken {
	/// Surface form after applying the upstream `case` column,
	/// wrapped in its pre- and post-punctuation.
	pub text: String,
	/// Upstream speaker id within the call.
	pub speaker: u32,
	/// Token start time in seconds, when present.
	pub start: Option<f32>,
	/// Token end time in seconds, when present.
	pub end: Option<f32>,
}

/// Earnings-22: global accented-English earnings calls with
/// transcripts.
///
/// `get_item` lazily decodes a `[1, T_i]` F32 mono waveform at the
/// file's native sample rate; `labels()` is the resident `[N]` F32
/// dialect-family index into [`dialects`](Self::dialects),
/// `country_ids()` the `[N]` F32 index into
/// [`countries`](Self::countries), `durations()` the `[N]` upstream
/// audio lengths in seconds, `sample_rates()` the `[N]` native Hz
/// rates, `eval()` the `[N]` subset10 flags, `speaker_counts()` the
/// `[N]` unique-speaker counts, and `transcripts()` the `[N, K]`
/// padded reconstructed-text byte matrix.
pub struct Earnings22 {
	labels: Matrix,
	country_ids: Matrix,
	durations: Matrix,
	sample_rates: Matrix,
	channels: Matrix,
	eval: Matrix,
	speaker_counts: Matrix,
	transcripts: Matrix,
	transcript_lengths: Matrix,
	clips: Vec<String>,
	dialects: Vec<String>,
	countries: Vec<String>,
	pack_dir: PathBuf,
	engine: Runtime,
}

impl Earnings22 {
	/// Fetch, verify, index, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors and metadata/transcript
	/// parse errors while materializing the extracted index.
	pub fn decode(config: &Earnings22Config) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &Earnings22Config,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&EARNINGS22_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_index(&dir, &extracted)?;
		}

		let dialects = read_lines(&extracted, "dialects.txt")?;
		let countries = read_lines(&extracted, "countries.txt")?;
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read earnings22 index", error))?;
		let rows = crate::core::csv::parse("earnings22", &index)?;
		let count = rows.len();
		let mut max_text = 0_usize;
		for record in &rows {
			if record.len() != 9 {
				return Err(Error::data_loss(format!(
					"earnings22 index row has {} fields, expected 9",
					record.len()
				)));
			}
			max_text = max_text.max(record[8].len());
		}
		let mut labels = Vec::with_capacity(count);
		let mut country_ids = Vec::with_capacity(count);
		let mut durations = Vec::with_capacity(count);
		let mut sample_rates = Vec::with_capacity(count);
		let mut channels = Vec::with_capacity(count);
		let mut eval = Vec::with_capacity(count);
		let mut speaker_counts = Vec::with_capacity(count);
		let mut transcripts = vec![0.0f32; count * max_text];
		let mut transcript_lengths = Vec::with_capacity(count);
		for (row, record) in rows.iter().enumerate() {
			labels.push(name_index(&dialects, &record[1], "dialect")?);
			country_ids.push(name_index(&countries, &record[2], "country")?);
			durations.push(parse_field(record[3].as_str(), row, "duration")?);
			sample_rates.push(parse_field(record[4].as_str(), row, "sample rate")?);
			channels.push(parse_field(record[5].as_str(), row, "channels")?);
			eval.push(parse_field(record[6].as_str(), row, "eval flag")?);
			speaker_counts.push(parse_field(record[7].as_str(), row, "speaker count")?);
			let bytes = record[8].as_bytes();
			transcript_lengths.push(bytes.len() as f32);
			for (col, &byte) in bytes.iter().enumerate() {
				transcripts[row * max_text + col] = f32::from(byte);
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
					name: "country_ids",
					shape: vec![country_ids.len()],
					values: country_ids,
				},
				MatrixData {
					name: "durations",
					shape: vec![durations.len()],
					values: durations,
				},
				MatrixData {
					name: "sample_rates",
					shape: vec![sample_rates.len()],
					values: sample_rates,
				},
				MatrixData {
					name: "channels",
					shape: vec![channels.len()],
					values: channels,
				},
				MatrixData {
					name: "eval",
					shape: vec![eval.len()],
					values: eval,
				},
				MatrixData {
					name: "speaker_counts",
					shape: vec![speaker_counts.len()],
					values: speaker_counts,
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
		config: &Earnings22Config,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let dir = root.join(PACK_DIR);
		let extracted = dir.join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read earnings22 index", error))?;
		let rows = crate::core::csv::parse("earnings22", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		let dialects = read_lines(&extracted, "dialects.txt")?;
		let countries = read_lines(&extracted, "countries.txt")?;
		Ok(Self {
			labels: decoded.upload("labels", engine)?,
			country_ids: decoded.upload("country_ids", engine)?,
			durations: decoded.upload("durations", engine)?,
			sample_rates: decoded.upload("sample_rates", engine)?,
			channels: decoded.upload("channels", engine)?,
			eval: decoded.upload("eval", engine)?,
			speaker_counts: decoded.upload("speaker_counts", engine)?,
			transcripts: decoded.upload("transcripts", engine)?,
			transcript_lengths: decoded.upload("transcript_lengths", engine)?,
			clips,
			dialects,
			countries,
			pack_dir: dir,
			engine: engine.clone(),
		})
	}

	/// Sorted major dialect families present in the corpus; label
	/// index `i` names `dialects()[i]`.
	#[must_use]
	pub fn dialects(&self) -> &[String] {
		&self.dialects
	}

	/// Sorted countries present in the corpus; country index `i`
	/// names `countries()[i]`.
	#[must_use]
	pub fn countries(&self) -> &[String] {
		&self.countries
	}

	/// Full `[N]` F32 dialect-family index matrix on the owning
	/// engine; indices into [`dialects`](Self::dialects).
	#[must_use]
	pub const fn labels(&self) -> &Matrix {
		&self.labels
	}

	/// Full `[N]` F32 country index matrix on the owning engine;
	/// indices into [`countries`](Self::countries).
	#[must_use]
	pub const fn country_ids(&self) -> &Matrix {
		&self.country_ids
	}

	/// Full `[N]` F32 call durations in seconds on the owning engine.
	#[must_use]
	pub const fn durations(&self) -> &Matrix {
		&self.durations
	}

	/// Full `[N]` F32 native sample rates in Hz on the owning engine.
	#[must_use]
	pub const fn sample_rates(&self) -> &Matrix {
		&self.sample_rates
	}

	/// Full `[N]` F32 channel counts on the owning engine
	/// (1 = mono, 2 = joint stereo; 44 files are stereo).
	#[must_use]
	pub const fn channels(&self) -> &Matrix {
		&self.channels
	}

	/// Full `[N]` F32 eval-subset flags on the owning engine
	/// (1 = member of the upstream subset10 accent benchmark).
	#[must_use]
	pub const fn eval(&self) -> &Matrix {
		&self.eval
	}

	/// Full `[N]` F32 unique-speaker counts on the owning engine.
	#[must_use]
	pub const fn speaker_counts(&self) -> &Matrix {
		&self.speaker_counts
	}

	/// Full `[N, K]` F32 padded reconstructed-transcript byte matrix
	/// on the owning engine.
	#[must_use]
	pub const fn transcripts(&self) -> &Matrix {
		&self.transcripts
	}

	/// Full `[N]` F32 transcript byte lengths on the owning engine.
	#[must_use]
	pub const fn transcript_lengths(&self) -> &Matrix {
		&self.transcript_lengths
	}

	/// Call file stem of row `index`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside the dataset.
	pub fn clip_id(&self, index: i64) -> Result<&str> {
		if index < 0 || index >= self.len() {
			return Err(Error::out_of_range(
				"earnings22 index is outside the dataset",
			));
		}
		Ok(&self.clips[index as usize])
	}

	/// Lazily decode call `index` to a `[C_i, T_i]` F32 waveform at
	/// its native sample rate on the owning engine; `channels()`
	/// records whether the file is mono or joint stereo.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index and the
	/// [`oa::audio::decode_file_on`] errors when the pinned MP3 member
	/// does not decode to one or two channels.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		let stem = self.clip_id(index)?;
		let audio = oa::audio::decode_file_on(&self.engine, self.pack_dir.join(format!("{stem}.mp3")))?;
		let channels = audio.as_matrix().shape()[0];
		if !(1..=2).contains(&channels) {
			return Err(Error::data_loss(format!(
				"earnings22 call {stem} decoded to {channels} channels"
			)));
		}
		Ok(audio.as_matrix().clone())
	}

	/// Parse the word-timestamped `.nlp` transcript of call `index`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index, I/O errors
	/// reading the member, and `data_loss` on malformed rows.
	pub fn tokens(&self, index: i64) -> Result<Vec<TranscriptToken>> {
		let stem = self.clip_id(index)?;
		let data = std::fs::read(self.pack_dir.join(format!("{stem}.nlp")))
			.map_err(|error| Error::io("read earnings22 transcript", error))?;
		parse_nlp(&data, stem)
	}
}

impl Dataset for Earnings22 {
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

/// Name -> index into a sorted list.
fn name_index(names: &[String], name: &str, kind: &str) -> Result<f32> {
	names
		.iter()
		.position(|item| item == name)
		.map(|index| index as f32)
		.ok_or_else(|| Error::data_loss(format!("earnings22 {kind} '{name}' is unknown")))
}

/// Parse one numeric index field.
fn parse_field(field: &str, row: usize, name: &str) -> Result<f32> {
	field
		.parse::<f32>()
		.map_err(|_| Error::data_loss(format!("earnings22 index row {row} {name} is not numeric")))
}

/// Read an `extracted/<name>` line list.
fn read_lines(extracted: &std::path::Path, name: &str) -> Result<Vec<String>> {
	let data = std::fs::read(extracted.join(name))
		.map_err(|error| Error::io("read earnings22 line list", error))?;
	let text = String::from_utf8(data)
		.map_err(|_| Error::data_loss("earnings22 line list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Apply the upstream `case` column to one token.
fn apply_case(token: &str, case: &str) -> String {
	match case {
		"UC" => {
			let mut chars = token.chars();
			match chars.next() {
				Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
				None => String::new(),
			}
		}
		"CA" => token.to_uppercase(),
		_ => token.to_owned(),
	}
}

/// Parse one `*.nlp` member into word-timestamped tokens. The first
/// line is the `token|speaker|...` header. Fields are token, speaker,
/// ts, endTs, punctuation, prepunctuation, case, tags; empty or
/// non-numeric timestamps yield `None`.
fn parse_nlp(data: &[u8], stem: &str) -> Result<Vec<TranscriptToken>> {
	let text = String::from_utf8_lossy(data);
	let mut tokens = Vec::new();
	for (line_no, line) in text.lines().enumerate().skip(1) {
		if line.is_empty() {
			continue;
		}
		let fields: Vec<&str> = line.split('|').collect();
		if fields.len() != 8 {
			return Err(Error::data_loss(format!(
				"earnings22 {stem}.nlp line {} has {} fields, expected 8",
				line_no + 1,
				fields.len()
			)));
		}
		let speaker = fields[1].parse::<u32>().map_err(|_| {
			Error::data_loss(format!(
				"earnings22 {stem}.nlp line {} speaker is not numeric",
				line_no + 1
			))
		})?;
		let parse_ts = |field: &str| field.parse::<f32>().ok();
		let mut text = String::with_capacity(fields[0].len() + fields[5].len() + fields[4].len());
		text.push_str(fields[5]);
		text.push_str(&apply_case(fields[0], fields[6]));
		text.push_str(fields[4]);
		tokens.push(TranscriptToken {
			text,
			speaker,
			start: parse_ts(fields[2]),
			end: parse_ts(fields[3]),
		});
	}
	Ok(tokens)
}

/// Reconstruct the spoken text of one call from its tokens: tokens
/// are space-joined; their punctuation stays attached.
fn reconstruct(tokens: &[TranscriptToken]) -> String {
	let mut text = String::new();
	for (i, token) in tokens.iter().enumerate() {
		if i > 0 {
			text.push(' ');
		}
		text.push_str(&token.text);
	}
	text
}

/// Materialize `extracted/index.csv`, `dialects.txt`, and
/// `countries.txt` from the verified flat members. Idempotent: the
/// caller only enters when `index.csv` is absent.
///
/// Probe one MP3 member's channel count from its first MPEG audio
/// frame header. Skips the ID3v2 tag, then scans for frame sync; the
/// channel-mode field maps 3 to mono and 0/1/2 to stereo.
fn mp3_channels(data: &[u8], stem: &str) -> Result<u32> {
	let mut offset = 0_usize;
	if data.len() >= 10 && &data[..3] == b"ID3" {
		let size = (usize::from(data[6] & 0x7f) << 21)
			| (usize::from(data[7] & 0x7f) << 14)
			| (usize::from(data[8] & 0x7f) << 7)
			| usize::from(data[9] & 0x7f);
		offset = 10 + size;
	}
	let window = data.len().min(offset + 65_536);
	let mut i = offset;
	while i + 4 <= window {
		if data[i] == 0xff && data[i + 1] & 0xe0 == 0xe0 {
			let mode = (data[i + 3] >> 6) & 0x3;
			return Ok(if mode == 3 { 1 } else { 2 });
		}
		i += 1;
	}
	Err(Error::data_loss(format!(
		"earnings22 {stem}.mp3 has no MPEG frame header"
	)))
}

/// Index rows are `id,"dialect","country",duration,rate,channels,
/// eval,speakers,"text"`; the dialect and country names resolve to
/// their list indices at decode. The eval flag marks the ten files of
/// the upstream subset10 accent benchmark.
fn extract_index(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	const EVAL_IDS: [&str; 10] = [
		"4453225", "4469088", "4470684", "4474506", "4479944", "4481952", "4482383", "4482613",
		"4483937", "4485192",
	];
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear earnings22 partial index", error))?;
	}
	std::fs::create_dir_all(&staging)
		.map_err(|error| Error::io("create earnings22 index dir", error))?;

	let meta = std::fs::read(dir.join("metadata.csv"))
		.map_err(|error| Error::io("read earnings22 metadata", error))?;

	let mut index = String::new();
	let mut dialects: Vec<String> = Vec::new();
	let mut countries: Vec<String> = Vec::new();
	for (row_no, line) in String::from_utf8_lossy(&meta).lines().enumerate().skip(1) {
		if line.is_empty() {
			continue;
		}
		let fields: Vec<&str> = line.split(',').collect();
		if fields.len() != 8 {
			return Err(Error::data_loss(format!(
				"earnings22 metadata.csv row {} has {} fields, expected 8",
				row_no + 1,
				fields.len()
			)));
		}
		let stem = fields[0];
		let nlp_path = dir.join(format!("{stem}.nlp"));
		let nlp =
			std::fs::read(&nlp_path).map_err(|error| Error::io("read earnings22 transcript", error))?;
		let tokens = parse_nlp(&nlp, stem)?;
		let text = reconstruct(&tokens);
		let mut seen = std::collections::BTreeSet::new();
		for token in &tokens {
			seen.insert(token.speaker);
		}
		let speakers = seen.len();
		let dialect = fields[4];
		if !dialects.iter().any(|name| name == dialect) {
			dialects.push(dialect.to_owned());
		}
		let country = fields[2];
		if !countries.iter().any(|name| name == country) {
			countries.push(country.to_owned());
		}
		let is_eval = u8::from(EVAL_IDS.contains(&stem));
		let mp3 = std::fs::read(dir.join(format!("{stem}.mp3")))
			.map_err(|error| Error::io("read earnings22 media member", error))?;
		let channels = mp3_channels(&mp3, stem)?;
		index.push_str(&format!(
			"{stem},\"{}\",\"{}\",{},{},{},{},{},\"{}\"\n",
			dialect.replace('"', "\"\""),
			country.replace('"', "\"\""),
			fields[6],
			fields[7],
			channels,
			is_eval,
			speakers,
			text.replace('"', "\"\"")
		));
	}
	if index.is_empty() {
		return Err(Error::data_loss("earnings22 metadata has no rows"));
	}

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write earnings22 index", error))?;
	dialects.sort_unstable();
	std::fs::write(staging.join("dialects.txt"), dialects.join("\n"))
		.map_err(|error| Error::io("write earnings22 dialect list", error))?;
	countries.sort_unstable();
	std::fs::write(staging.join("countries.txt"), countries.join("\n"))
		.map_err(|error| Error::io("write earnings22 country list", error))?;
	if extracted.exists() {
		std::fs::remove_dir_all(extracted)
			.map_err(|error| Error::io("replace earnings22 index", error))?;
	}
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("publish earnings22 index", error))?;
	Ok(())
}
