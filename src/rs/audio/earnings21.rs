//! Earnings-21 earnings calls as a lazy [`oa::data::Dataset`].
//!
//! The pack pins 180 flat members of `revdotcom/speech-datasets`
//! @`c05ab6fd` — 44 mono MP3 calls plus their `*.nlp` token
//! transcripts, `*.wer_tag.json` entity sidecars, `*.rttm` diarization
//! files, and three metadata CSVs — under `earnings21/1.0.0`. Members
//! are usable in place; first load writes `extracted/index.csv`,
//! `sectors.txt`, and `companies.txt` by joining
//! `file_metadata.csv` with the reconstructed `*.nlp` text. Only the
//! `[N]` F32 sector index, `[N]` durations, `[N]` native sample rates,
//! `[N]` eval-subset flags, `[N]` speaker counts, and `[N, K]`
//! transcript matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, T_i]` F32
//! mono waveform at the file's native rate through [`oa::audio`].
//!
//! Sample rates are heterogeneous across calls (11,025–44,100 Hz);
//! `sample_rates()` carries each file's rate and `waveform` returns
//! native-rate samples — resampling is a downstream concern. `*.nlp`
//! rows carry `token|speaker|ts|endTs|punctuation|case|tags|wer_tags`
//! behind one header line; `ts`/`endTs` may be empty. The index stores
//! the reconstructed spoken text (token + case + trailing punctuation),
//! which is the canonical ASR training target.

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};

#[path = "earnings21.gen.rs"]
mod generated;

pub(crate) use generated::EARNINGS21_PACK;
pub use generated::Earnings21Config;

const PACK_DIR: &str = "earnings21/1.0.0";

/// One word-timestamped `.nlp` transcript token.
///
/// `start`/`end` are seconds into the owning call; `None` marks rows
/// whose upstream `ts`/`endTs` fields were empty or non-numeric
/// (one upstream cell carries a stray `.`).
#[derive(Clone, Debug)]
pub struct TranscriptToken {
	/// Surface form after applying the upstream `case` column.
	pub text: String,
	/// Upstream speaker id within the call.
	pub speaker: u32,
	/// Token start time in seconds, when present.
	pub start: Option<f32>,
	/// Token end time in seconds, when present.
	pub end: Option<f32>,
}

/// Earnings-21: spontaneous earnings-call speech with transcripts.
///
/// `get_item` lazily decodes a `[1, T_i]` F32 mono waveform at the
/// file's native sample rate; `labels()` is the resident `[N]` F32
/// sector index into [`sectors`](Self::sectors), `durations()` the
/// `[N]` upstream audio lengths in seconds, `sample_rates()` the `[N]`
/// native Hz rates, `eval()` the `[N]` eval-subset flags,
/// `speaker_counts()` the `[N]` unique-speaker counts, and
/// `transcripts()` the `[N, K]` padded reconstructed-text byte matrix.
pub struct Earnings21 {
	labels: Matrix,
	durations: Matrix,
	sample_rates: Matrix,
	eval: Matrix,
	speaker_counts: Matrix,
	transcripts: Matrix,
	transcript_lengths: Matrix,
	clips: Vec<String>,
	sectors: Vec<String>,
	companies: Vec<String>,
	pack_dir: PathBuf,
	engine: Runtime,
}

impl Earnings21 {
	/// Fetch, verify, index, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors and metadata/transcript
	/// parse errors while materializing the extracted index.
	pub fn decode(config: &Earnings21Config) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &Earnings21Config,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&EARNINGS21_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_index(&dir, &extracted)?;
		}

		let sectors = read_lines(&extracted, "sectors.txt")?;
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read earnings21 index", error))?;
		let rows = crate::core::csv::parse("earnings21", &index)?;
		let count = rows.len();
		let mut max_text = 0_usize;
		for record in &rows {
			if record.len() != 7 {
				return Err(Error::data_loss(format!(
					"earnings21 index row has {} fields, expected 7",
					record.len()
				)));
			}
			max_text = max_text.max(record[6].len());
		}
		let mut labels = Vec::with_capacity(count);
		let mut durations = Vec::with_capacity(count);
		let mut sample_rates = Vec::with_capacity(count);
		let mut eval = Vec::with_capacity(count);
		let mut speaker_counts = Vec::with_capacity(count);
		let mut transcripts = vec![0.0f32; count * max_text];
		let mut transcript_lengths = Vec::with_capacity(count);
		for (row, record) in rows.iter().enumerate() {
			labels.push(sector_index(&sectors, &record[1])?);
			durations.push(parse_field(record[2].as_str(), row, "duration")?);
			sample_rates.push(parse_field(record[3].as_str(), row, "sample rate")?);
			eval.push(parse_field(record[4].as_str(), row, "eval flag")?);
			speaker_counts.push(parse_field(record[5].as_str(), row, "speaker count")?);
			let bytes = record[6].as_bytes();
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
		config: &Earnings21Config,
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
			.map_err(|error| Error::io("read earnings21 index", error))?;
		let rows = crate::core::csv::parse("earnings21", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		let sectors = read_lines(&extracted, "sectors.txt")?;
		let companies = read_lines(&extracted, "companies.txt")?;
		Ok(Self {
			labels: decoded.upload("labels", engine)?,
			durations: decoded.upload("durations", engine)?,
			sample_rates: decoded.upload("sample_rates", engine)?,
			eval: decoded.upload("eval", engine)?,
			speaker_counts: decoded.upload("speaker_counts", engine)?,
			transcripts: decoded.upload("transcripts", engine)?,
			transcript_lengths: decoded.upload("transcript_lengths", engine)?,
			clips,
			sectors,
			companies,
			pack_dir: dir,
			engine: engine.clone(),
		})
	}

	/// Sorted financial sectors present in the corpus; sector label
	/// index `i` names `sectors()[i]`.
	#[must_use]
	pub fn sectors(&self) -> &[String] {
		&self.sectors
	}

	/// Sorted company names present in the corpus.
	#[must_use]
	pub fn companies(&self) -> &[String] {
		&self.companies
	}

	/// Full `[N]` F32 sector index matrix on the owning engine;
	/// indices into [`sectors`](Self::sectors).
	#[must_use]
	pub const fn labels(&self) -> &Matrix {
		&self.labels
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

	/// Full `[N]` F32 eval-subset flags on the owning engine
	/// (1 = member of the upstream eval subset).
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
				"earnings21 index is outside the dataset",
			));
		}
		Ok(&self.clips[index as usize])
	}

	/// Lazily decode call `index` to a `[1, T_i]` F32 mono waveform
	/// at its native sample rate on the owning engine.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index and the
	/// [`oa::audio::decode_file_on`] errors when the pinned MP3 member
	/// does not decode to a mono stream.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		let stem = self.clip_id(index)?;
		let audio = oa::audio::decode_file_on(&self.engine, self.pack_dir.join(format!("{stem}.mp3")))?;
		if audio.as_matrix().shape()[0] != 1 {
			return Err(Error::data_loss(format!(
				"earnings21 call {stem} is not mono MP3"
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
			.map_err(|error| Error::io("read earnings21 transcript", error))?;
		parse_nlp(&data, stem)
	}
}

impl Dataset for Earnings21 {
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

/// Sector name -> index into `sectors`.
fn sector_index(sectors: &[String], sector: &str) -> Result<f32> {
	sectors
		.iter()
		.position(|name| name == sector)
		.map(|index| index as f32)
		.ok_or_else(|| Error::data_loss(format!("earnings21 sector '{sector}' is unknown")))
}

/// Parse one numeric index field.
fn parse_field(field: &str, row: usize, name: &str) -> Result<f32> {
	field
		.parse::<f32>()
		.map_err(|_| Error::data_loss(format!("earnings21 index row {row} {name} is not numeric")))
}

/// Read an `extracted/<name>` line list.
fn read_lines(extracted: &std::path::Path, name: &str) -> Result<Vec<String>> {
	let data = std::fs::read(extracted.join(name))
		.map_err(|error| Error::io("read earnings21 line list", error))?;
	let text = String::from_utf8(data)
		.map_err(|_| Error::data_loss("earnings21 line list is not valid UTF-8"))?;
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
/// line is the `token|speaker|...` header.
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
				"earnings21 {stem}.nlp line {} has {} fields, expected 8",
				line_no + 1,
				fields.len()
			)));
		}
		let speaker = fields[1].parse::<u32>().map_err(|_| {
			Error::data_loss(format!(
				"earnings21 {stem}.nlp line {} speaker is not numeric",
				line_no + 1
			))
		})?;
		let parse_ts = |field: &str| field.parse::<f32>().ok();
		let mut text = apply_case(fields[0], fields[5]);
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
/// are space-joined; trailing punctuation stays attached to its token.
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

/// Materialize `extracted/index.csv`, `sectors.txt`, and
/// `companies.txt` from the verified flat members. Idempotent: the
/// caller only enters when `index.csv` is absent.
///
/// Index rows are `id,"sector",duration,rate,eval,speakers,"text"`;
/// the sector name resolves to its `sectors.txt` index at decode.
fn extract_index(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear earnings21 partial index", error))?;
	}
	std::fs::create_dir_all(&staging)
		.map_err(|error| Error::io("create earnings21 index dir", error))?;

	let meta = std::fs::read(dir.join("file_metadata.csv"))
		.map_err(|error| Error::io("read earnings21 file metadata", error))?;
	let eval_meta = std::fs::read(dir.join("eval10_metadata.csv"))
		.map_err(|error| Error::io("read earnings21 eval metadata", error))?;
	let eval_ids: Vec<String> = String::from_utf8_lossy(&eval_meta)
		.lines()
		.skip(1)
		.filter_map(|line| line.split(',').next().map(str::to_owned))
		.collect();

	let mut index = String::new();
	let mut sectors: Vec<String> = Vec::new();
	let mut companies: Vec<String> = Vec::new();
	for (row_no, line) in String::from_utf8_lossy(&meta).lines().enumerate().skip(1) {
		if line.is_empty() {
			continue;
		}
		let fields: Vec<&str> = line.split(',').collect();
		if fields.len() != 9 {
			return Err(Error::data_loss(format!(
				"earnings21 file_metadata.csv row {} has {} fields, expected 9",
				row_no + 1,
				fields.len()
			)));
		}
		let stem = fields[0];
		let nlp_path = dir.join(format!("{stem}.nlp"));
		let nlp =
			std::fs::read(&nlp_path).map_err(|error| Error::io("read earnings21 transcript", error))?;
		let tokens = parse_nlp(&nlp, stem)?;
		let text = reconstruct(&tokens);
		let sector = fields[5];
		if !sectors.iter().any(|name| name == sector) {
			sectors.push(sector.to_owned());
		}
		let company = fields[3];
		if !companies.iter().any(|name| name == company) {
			companies.push(company.to_owned());
		}
		let is_eval = u8::from(eval_ids.iter().any(|id| id == stem));
		index.push_str(&format!(
			"{stem},\"{}\",{},{},{},{},\"{}\"\n",
			sector.replace('"', "\"\""),
			fields[1],
			fields[2],
			is_eval,
			fields[7],
			text.replace('"', "\"\"")
		));
	}
	if index.is_empty() {
		return Err(Error::data_loss("earnings21 file metadata has no rows"));
	}

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write earnings21 index", error))?;
	sectors.sort_unstable();
	std::fs::write(staging.join("sectors.txt"), sectors.join("\n"))
		.map_err(|error| Error::io("write earnings21 sector list", error))?;
	companies.sort_unstable();
	std::fs::write(staging.join("companies.txt"), companies.join("\n"))
		.map_err(|error| Error::io("write earnings21 company list", error))?;
	if extracted.exists() {
		std::fs::remove_dir_all(extracted)
			.map_err(|error| Error::io("replace earnings21 index", error))?;
	}
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("publish earnings21 index", error))?;
	Ok(())
}
