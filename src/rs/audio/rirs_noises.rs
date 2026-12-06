//! OpenSLR SLR28 room impulse responses and noises as a lazy
//! [`oa::data::Dataset`].
//!
//! `rirs_noises.zip` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `rirs_noises/1.0.0`. First load streams the archive to land clips
//! under `extracted/wav/<member-path>` and writes
//! `extracted/index.csv` (`member,kind,channels,length`) plus `kinds.txt`
//! listing the top-level collections (`pointsource_noises`,
//! `real_rirs_isotropic_noises`, `simulated_rirs`) in index order.
//! Upstream multichannel WAVE_FORMAT_EXTENSIBLE array RIRs (272
//! members, fmt tag 0xFFFE) are not PCM-decodable and are excluded
//! from the index — the exclusion count is written to
//! `extracted/skipped.txt`. Only `[N]` F32 kind and sample-count
//! matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, T]` F32
//! mono waveform through [`oa::audio`].
//!
//! The corpus carries no official split; `kinds()` carries the
//! collection membership a consumer partitions on — for example
//! holding whole simulated room sets out for unseen-room evaluation.
//! Licensed Apache-2.0.

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "rirs_noises.gen.rs"]
mod generated;

pub(crate) use generated::RIRS_NOISES_PACK;
pub use generated::{RirsNoisesConfig, SAMPLE_RATE};

const PACK_DIR: &str = "rirs_noises/1.0.0";
const ZIP_MEMBER: &str = "rirs_noises.zip";

/// OpenSLR SLR28 `RIRS_NOISES`: simulated and real room impulse
/// responses plus isotropic and point-source noises, 16 kHz mono WAV.
///
/// `get_item` lazily decodes a `[1, T]` F32 mono waveform at
/// [`SAMPLE_RATE`] Hz; `kinds()` is the resident `[N]` F32 collection
/// index into [`kind_names`](Self::kind_names) and `lengths()` the
/// `[N]` sample counts.
pub struct RirsNoises {
	kinds: Matrix,
	lengths: Matrix,
	clips: Vec<String>,
	kind_names: Vec<String>,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl RirsNoises {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, zip decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &RirsNoisesConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &RirsNoisesConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&RIRS_NOISES_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archive(&dir, &extracted)?;
		}

		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read rirs_noises index", error))?;
		let rows = crate::core::csv::parse("rirs_noises", &index)?;
		let mut kinds = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			if record.len() != 4 {
				return Err(Error::data_loss(format!(
					"rirs_noises index row {row} has {} fields, expected 4",
					record.len()
				)));
			}
			for (column, out) in [(&record[1], &mut kinds), (&record[3], &mut lengths)] {
				out.push(column.parse::<f32>().map_err(|_| {
					Error::data_loss(format!("rirs_noises index row {row} field is not numeric"))
				})?);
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
	/// when `callback` aborts the fetch.
	pub fn load_with_progress_on(
		engine: &Runtime,
		config: &RirsNoisesConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read rirs_noises index", error))?;
		let rows = crate::core::csv::parse("rirs_noises", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		Ok(Self {
			kinds: decoded.upload("kinds", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			clips,
			kind_names: read_kinds(&extracted)?,
			wav_dir: extracted.join("wav"),
			engine: engine.clone(),
		})
	}

	/// Resident `[N]` F32 collection indices into
	/// [`kind_names`](Self::kind_names).
	#[must_use]
	pub fn kinds(&self) -> &Matrix {
		&self.kinds
	}

	/// Resident `[N]` F32 per-clip sample counts for length bucketing.
	#[must_use]
	pub fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Collection names (`pointsource_noises`,
	/// `real_rirs_isotropic_noises`, `simulated_rirs`) in index order.
	#[must_use]
	pub fn kind_names(&self) -> &[String] {
		&self.kind_names
	}

	/// Member-relative clip id for `index`, or `out_of_range`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn clip_id(&self, index: i64) -> Result<&String> {
		if index < 0 || index as usize >= self.clips.len() {
			return Err(Error::out_of_range(format!(
				"rirs_noises clip index {index} out of range 0..{}",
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
				"rirs_noises clip {file} is not {SAMPLE_RATE} Hz mono WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for RirsNoises {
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

/// Read `extracted/kinds.txt` (one collection per line, index order).
fn read_kinds(extracted: &std::path::Path) -> Result<Vec<String>> {
	let data = std::fs::read(extracted.join("kinds.txt"))
		.map_err(|error| Error::io("read rirs_noises kind list", error))?;
	let text = String::from_utf8(data)
		.map_err(|_| Error::data_loss("rirs_noises kind list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Materialize `extracted/index.csv`, `kinds.txt`, and
/// `extracted/wav/<member-path>` from the verified zip. Idempotent:
/// the caller only enters when `index.csv` is absent.
fn extract_archive(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear rirs_noises partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create rirs_noises wav dir", error))?;
	let zip_path = dir.join(ZIP_MEMBER);

	let mut index = String::new();
	let mut kinds: Vec<String> = Vec::new();
	let mut count = 0_usize;
	let mut skipped = 0_usize;
	extract::walk_zip_file(
		&zip_path,
		|name| name.ends_with(".wav"),
		|name, data| {
			// RIRS_NOISES/<kind>/.../<name>.wav
			let Some(rest) = name.strip_prefix("RIRS_NOISES/") else {
				return Ok(());
			};
			let member = rest.strip_suffix(".wav").unwrap_or(rest);
			let kind = member.split('/').next().unwrap_or(member);
			let kind_index = match kinds.iter().position(|name| name == kind) {
				Some(index) => index,
				None => {
					kinds.push(kind.to_owned());
					kinds.len() - 1
				}
			};
			// WAVE_FORMAT_EXTENSIBLE multichannel members are
			// upstream array RIRs; the pack indexes PCM only.
			let fmt = data
				.windows(4)
				.position(|w| w == b"fmt ")
				.and_then(|i| data.get(i + 8..i + 10))
				.map(|b| u16::from_le_bytes([b[0], b[1]]));
			if fmt != Some(1) {
				skipped += 1;
				return Ok(());
			}
			let parsed = wav::parse(data)?;
			if parsed.sample_rate != SAMPLE_RATE as u32
				|| !(1..=2).contains(&parsed.channels)
				|| parsed.bits_per_sample != 16
			{
				return Err(Error::data_loss(format!(
					"rirs_noises clip {name} is {} Hz x {} x {}-bit, expected {SAMPLE_RATE} Hz PCM16",
					parsed.sample_rate, parsed.channels, parsed.bits_per_sample
				)));
			}
			let samples = parsed.pcm.len() / 2 / parsed.channels as usize;
			index.push_str(&format!(
				"{member},{kind_index},{},{samples}\n",
				parsed.channels
			));
			let out = staging.join("wav").join(format!("{member}.wav"));
			if let Some(parent) = out.parent() {
				std::fs::create_dir_all(parent)
					.map_err(|error| Error::io("create rirs_noises member dir", error))?;
			}
			std::fs::write(&out, data).map_err(|error| Error::io("write rirs_noises clip", error))?;
			count += 1;
			Ok(())
		},
	)?;
	if count == 0 {
		return Err(Error::data_loss("rirs_noises archive carries no wav clips"));
	}

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write rirs_noises index", error))?;
	std::fs::write(staging.join("skipped.txt"), format!("{skipped}\n"))
		.map_err(|error| Error::io("write rirs_noises skip count", error))?;
	std::fs::write(staging.join("kinds.txt"), format!("{}\n", kinds.join("\n")))
		.map_err(|error| Error::io("write rirs_noises kind list", error))?;
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("rename rirs_noises extract", error))?;
	Ok(())
}
