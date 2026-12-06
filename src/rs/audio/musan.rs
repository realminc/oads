//! MUSAN music/speech/noise corpus as a lazy [`oa::data::Dataset`].
//!
//! `musan.tar.gz` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under `musan/1.0.0`.
//! First load streams the archive once to land `*.wav` clips under
//! `extracted/wav/<kind>/<source>/` and writes `extracted/index.csv`
//! (`stem,kind,source,length`) plus `kinds.txt` and `sources.txt`
//! listing the partition and provider directories in index order. Only
//! `[N]` F32 kind, source, and sample-count matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, T]` F32
//! mono waveform through [`oa::audio`].
//!
//! The corpus carries no official split; `kinds()` (0 = music,
//! 1 = noise, 2 = speech) and `sources()` (provider subdirectory)
//! carry the membership a consumer partitions on — for example
//! holding an entire noise source out for unseen-noise evaluation.
//! Licensed CC BY 4.0.

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "musan.gen.rs"]
mod generated;

pub(crate) use generated::MUSAN_PACK;
pub use generated::{MusanConfig, SAMPLE_RATE};

const PACK_DIR: &str = "musan/1.0.0";
const TAR_MEMBER: &str = "musan.tar.gz";
const KINDS: [&str; 3] = ["music", "noise", "speech"];

/// MUSAN: ~109 h of music, speech, and noise over several providers,
/// 16 kHz mono WAV.
///
/// `get_item` lazily decodes a `[1, T]` F32 mono waveform at
/// [`SAMPLE_RATE`] Hz; `kinds()` is the resident `[N]` F32 partition
/// index (0 = music, 1 = noise, 2 = speech), `sources()` the `[N]`
/// provider index into [`sources`](Self::sources), and `lengths()`
/// the `[N]` sample counts.
pub struct Musan {
	kinds: Matrix,
	sources: Matrix,
	lengths: Matrix,
	clips: Vec<String>,
	source_names: Vec<String>,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl Musan {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, tar decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &MusanConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &MusanConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&MUSAN_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archive(&dir, &extracted)?;
		}

		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read musan index", error))?;
		let rows = crate::core::csv::parse("musan", &index)?;
		let mut kinds = Vec::with_capacity(rows.len());
		let mut sources = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			if record.len() != 4 {
				return Err(Error::data_loss(format!(
					"musan index row {row} has {} fields, expected 4",
					record.len()
				)));
			}
			for (column, out) in [
				(&record[1], &mut kinds),
				(&record[2], &mut sources),
				(&record[3], &mut lengths),
			] {
				out.push(
					column
						.parse::<f32>()
						.map_err(|_| Error::data_loss(format!("musan index row {row} field is not numeric")))?,
				);
			}
		}
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "kinds",
					shape: vec![kinds.len()],
					values: kinds,
				},
				MatrixData {
					name: "sources",
					shape: vec![sources.len()],
					values: sources,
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
		config: &MusanConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read musan index", error))?;
		let rows = crate::core::csv::parse("musan", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		Ok(Self {
			kinds: decoded.upload("kinds", engine)?,
			sources: decoded.upload("sources", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			clips,
			source_names: read_lines(&extracted, "sources.txt")?,
			wav_dir: extracted.join("wav"),
			engine: engine.clone(),
		})
	}

	/// Resident `[N]` F32 partition indices: 0 = music, 1 = noise,
	/// 2 = speech.
	#[must_use]
	pub fn kinds(&self) -> &Matrix {
		&self.kinds
	}

	/// Resident `[N]` F32 provider indices into
	/// [`sources`](Self::sources).
	#[must_use]
	pub fn sources(&self) -> &Matrix {
		&self.sources
	}

	/// Resident `[N]` F32 per-clip sample counts for length bucketing.
	#[must_use]
	pub fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Provider subdirectory names ordered by source index.
	#[must_use]
	pub fn source_names(&self) -> &[String] {
		&self.source_names
	}

	/// `<kind>/<source>/<name>` clip id for `index`, or `out_of_range`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn clip_id(&self, index: i64) -> Result<&String> {
		if index < 0 || index as usize >= self.clips.len() {
			return Err(Error::out_of_range(format!(
				"musan clip index {index} out of range 0..{}",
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
	/// not 16 kHz mono WAV.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		let file = self.clip_id(index)?;
		let audio = oa::audio::decode_file_on(&self.engine, self.wav_dir.join(format!("{file}.wav")))?;
		if audio.sample_rate() != SAMPLE_RATE as u32 || audio.as_matrix().shape()[0] != 1 {
			return Err(Error::data_loss(format!(
				"musan clip {file} is not {SAMPLE_RATE} Hz mono WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for Musan {
	fn len(&self) -> i64 {
		i64::try_from(self.clips.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.waveform(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.get_item(index)?;
		let y = matrix::slice(&self.kinds, 0, index, index + 1)?;
		Ok(Sample::new_with_label(x, y))
	}
}

/// Read one `extracted/<name>` line-per-entry list.
fn read_lines(extracted: &std::path::Path, name: &str) -> Result<Vec<String>> {
	let data =
		std::fs::read(extracted.join(name)).map_err(|error| Error::io("read musan list", error))?;
	let text =
		String::from_utf8(data).map_err(|_| Error::data_loss("musan list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Materialize `extracted/index.csv`, `kinds.txt`, `sources.txt`, and
/// `extracted/wav/<kind>/<source>/*.wav` from the verified tar.gz.
/// Idempotent: the caller only enters when `index.csv` is absent.
fn extract_archive(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear musan partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create musan wav dir", error))?;
	let tar_path = dir.join(TAR_MEMBER);

	let mut index = String::new();
	let mut sources: Vec<String> = Vec::new();
	let mut count = 0_usize;
	extract::walk_tar_gz(&tar_path, |name, data| {
		// musan/<kind>/<source>/<name>.wav
		let Some(rest) = name.strip_prefix("musan/") else {
			return Ok(());
		};
		if !rest.ends_with(".wav") {
			return Ok(());
		}
		let mut parts = rest.split('/');
		let (Some(kind), Some(source), Some(file)) = (parts.next(), parts.next(), parts.next()) else {
			return Err(Error::data_loss(format!(
				"musan member {name} does not match <kind>/<source>/<name>.wav"
			)));
		};
		if parts.next().is_some() {
			return Err(Error::data_loss(format!(
				"musan member {name} nests deeper than <kind>/<source>/<name>.wav"
			)));
		}
		let kind_index = KINDS
			.iter()
			.position(|candidate| *candidate == kind)
			.ok_or_else(|| Error::data_loss(format!("musan member {name} has unknown kind '{kind}'")))?;
		let source_index = match sources.iter().position(|name| name == source) {
			Some(index) => index,
			None => {
				sources.push(source.to_owned());
				sources.len() - 1
			}
		};
		let parsed = wav::parse(data)?;
		if parsed.sample_rate != SAMPLE_RATE as u32
			|| parsed.channels != 1
			|| parsed.bits_per_sample != 16
		{
			return Err(Error::data_loss(format!(
				"musan clip {name} is {} Hz x {} x {}-bit, expected {SAMPLE_RATE} Hz mono PCM16",
				parsed.sample_rate, parsed.channels, parsed.bits_per_sample
			)));
		}
		let samples = parsed.pcm.len() / 2;
		let stem = file.strip_suffix(".wav").unwrap_or(file);
		index.push_str(&format!(
			"{kind}/{source}/{stem},{kind_index},{source_index},{samples}\n"
		));
		let dir = staging.join("wav").join(kind).join(source);
		std::fs::create_dir_all(&dir).map_err(|error| Error::io("create musan source dir", error))?;
		std::fs::write(dir.join(file), data).map_err(|error| Error::io("write musan clip", error))?;
		count += 1;
		Ok(())
	})?;
	if count == 0 {
		return Err(Error::data_loss("musan archive carries no wav clips"));
	}

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write musan index", error))?;
	std::fs::write(staging.join("kinds.txt"), format!("{}\n", KINDS.join("\n")))
		.map_err(|error| Error::io("write musan kind list", error))?;
	std::fs::write(
		staging.join("sources.txt"),
		format!("{}\n", sources.join("\n")),
	)
	.map_err(|error| Error::io("write musan source list", error))?;
	std::fs::rename(&staging, extracted).map_err(|error| Error::io("rename musan extract", error))?;
	Ok(())
}
