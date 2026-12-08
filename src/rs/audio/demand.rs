//! DEMAND multichannel acoustic noise corpus as a lazy
//! [`oa::data::Dataset`].
//!
//! Each `<env>_<rate>.zip` member is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `demand/1.0.0`. First load streams every zip to land
//! `extracted/wav/<env>/<rate>/chNN.wav` channel recordings and writes
//! `extracted/index.csv` (`env/rate/ch,env_idx,channel,rate,length`)
//! plus `envs.txt` listing the environments in sorted order. Only
//! `[N]` F32 environment, channel, sample-rate, and sample-count
//! matrices are resident; [`oa::data::Dataset::get_item`] lazily
//! decodes one `[1, T]` F32 mono waveform through [`oa::audio`].
//!
//! The corpus carries no official split; `environments()` (into
//! [`Demand::env_names`]), `channels()` (1..=16 channel
//! index), and `sample_rates()` (16000 or 48000) carry the membership
//! a consumer partitions on — for example holding an entire
//! environment out for unseen-noise evaluation. `SCAFE` ships only a
//! 48 kHz member upstream; every other environment has both rates.
//! Licensed CC BY 4.0 per the Zenodo record (upstream site text also
//! mentions CC BY-SA 4.0; see `license/demand/provenance.txt`).

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "demand.gen.rs"]
mod generated;

pub(crate) use generated::DEMAND_PACK;
pub use generated::DemandConfig;

const PACK_DIR: &str = "demand/1.0.0";

/// DEMAND: 16-channel environmental noise recordings in 18
/// environments (~5 min per channel, 16 and 48 kHz variants).
///
/// `get_item` lazily decodes a `[1, T]` F32 mono waveform;
/// `environments()` is the resident `[N]` F32 environment index into
/// [`env_names`](Self::env_names), `channels()` the `[N]` channel
/// number, `sample_rates()` the `[N]` recording rate, and `lengths()`
/// the `[N]` sample counts.
pub struct Demand {
	environments: Matrix,
	channels: Matrix,
	sample_rates: Matrix,
	lengths: Matrix,
	clips: Vec<String>,
	env_names: Vec<String>,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl Demand {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, zip decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &DemandConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &DemandConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&DEMAND_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archives(&dir, &extracted)?;
		}

		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read demand index", error))?;
		let rows = crate::core::csv::parse("demand", &index)?;
		let mut environments = Vec::with_capacity(rows.len());
		let mut channels = Vec::with_capacity(rows.len());
		let mut sample_rates = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			if record.len() != 5 {
				return Err(Error::data_loss(format!(
					"demand index row {row} has {} fields, expected 5",
					record.len()
				)));
			}
			for (column, out) in [
				(&record[1], &mut environments),
				(&record[2], &mut channels),
				(&record[3], &mut sample_rates),
				(&record[4], &mut lengths),
			] {
				out.push(
					column.parse::<f32>().map_err(|_| {
						Error::data_loss(format!("demand index row {row} field is not numeric"))
					})?,
				);
			}
		}
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "environments",
					shape: vec![environments.len()],
					values: environments,
				},
				MatrixData {
					name: "channels",
					shape: vec![channels.len()],
					values: channels,
				},
				MatrixData {
					name: "sample_rates",
					shape: vec![sample_rates.len()],
					values: sample_rates,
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
		config: &DemandConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read demand index", error))?;
		let rows = crate::core::csv::parse("demand", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		Ok(Self {
			environments: decoded.upload("environments", engine)?,
			channels: decoded.upload("channels", engine)?,
			sample_rates: decoded.upload("sample_rates", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			clips,
			env_names: read_lines(&extracted, "envs.txt")?,
			wav_dir: extracted.join("wav"),
			engine: engine.clone(),
		})
	}

	/// Resident `[N]` F32 environment indices into
	/// [`env_names`](Self::env_names).
	#[must_use]
	pub fn environments(&self) -> &Matrix {
		&self.environments
	}

	/// Resident `[N]` F32 channel numbers (1..=16).
	#[must_use]
	pub fn channels(&self) -> &Matrix {
		&self.channels
	}

	/// Resident `[N]` F32 recording rates (16000 or 48000).
	#[must_use]
	pub fn sample_rates(&self) -> &Matrix {
		&self.sample_rates
	}

	/// Resident `[N]` F32 per-clip sample counts for length bucketing.
	#[must_use]
	pub fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Environment names ordered by environment index.
	#[must_use]
	pub fn env_names(&self) -> &[String] {
		&self.env_names
	}

	/// `<env>/<rate>/chNN` clip id for `index`, or `out_of_range`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn clip_id(&self, index: i64) -> Result<&String> {
		if index < 0 || index as usize >= self.clips.len() {
			return Err(Error::out_of_range(format!(
				"demand clip index {index} out of range 0..{}",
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
	/// not mono WAV.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		let file = self.clip_id(index)?;
		let audio = oa::audio::decode_file_on(&self.engine, self.wav_dir.join(format!("{file}.wav")))?;
		if audio.as_matrix().shape()[0] != 1 {
			return Err(Error::data_loss(format!(
				"demand clip {file} is not mono WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for Demand {
	fn len(&self) -> i64 {
		i64::try_from(self.clips.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.waveform(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.get_item(index)?;
		let y = matrix::slice(&self.environments, 0, index, index + 1)?;
		Ok(Sample::new_with_label(x, y))
	}
}

/// Read one `extracted/<name>` line-per-entry list.
fn read_lines(extracted: &std::path::Path, name: &str) -> Result<Vec<String>> {
	let data =
		std::fs::read(extracted.join(name)).map_err(|error| Error::io("read demand list", error))?;
	let text =
		String::from_utf8(data).map_err(|_| Error::data_loss("demand list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Materialize `extracted/index.csv`, `envs.txt`, and
/// `extracted/wav/<env>/<rate>/chNN.wav` from the verified member
/// zips. Idempotent: the caller only enters when `index.csv` is
/// absent.
fn extract_archives(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear demand partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create demand wav dir", error))?;

	let mut index = String::new();
	let mut envs: Vec<String> = Vec::new();
	let mut count = 0_usize;
	for file in DEMAND_PACK.files {
		// <env>_<rate>.zip — SCAFE ships only a 48 kHz member upstream.
		let stem = file.name.strip_suffix(".zip").unwrap_or(file.name);
		let Some((env, rate)) = stem.split_once('_') else {
			return Err(Error::data_loss(format!(
				"demand member {} does not match <env>_<rate>.zip",
				file.name
			)));
		};
		let zip_path = dir.join(file.name);
		extract::walk_zip_file(
			&zip_path,
			|_| true,
			|name, data| {
				// <env>/chNN.wav
				let mut parts = name.split('/');
				let (Some(member_env), Some(file_name)) = (parts.next(), parts.next()) else {
					return Ok(());
				};
				if parts.next().is_some() || member_env != env || !file_name.ends_with(".wav") {
					return Ok(());
				}
				let parsed = wav::parse(data)?;
				if parsed.channels != 1 || parsed.bits_per_sample != 16 || parsed.format != 1 {
					return Err(Error::data_loss(format!(
						"demand clip {name} is {} Hz x {} x {}-bit format {}, expected mono PCM16",
						parsed.sample_rate, parsed.channels, parsed.bits_per_sample, parsed.format
					)));
				}
				let samples = parsed.pcm.len() / 2;
				let env_index = match envs.iter().position(|name| name == env) {
					Some(index) => index,
					None => {
						envs.push(env.to_owned());
						envs.len() - 1
					}
				};
				let channel = file_name
					.trim_start_matches("ch")
					.trim_end_matches(".wav")
					.parse::<u32>()
					.map_err(|_| Error::data_loss(format!("demand member {name} is not chNN.wav")))?;
				let clip_stem = file_name.strip_suffix(".wav").unwrap_or(file_name);
				index.push_str(&format!(
					"{env}/{rate}/{clip_stem},{env_index},{channel},{},{samples}\n",
					parsed.sample_rate
				));
				let out_dir = staging.join("wav").join(env).join(rate);
				std::fs::create_dir_all(&out_dir)
					.map_err(|error| Error::io("create demand env dir", error))?;
				std::fs::write(out_dir.join(file_name), data)
					.map_err(|error| Error::io("write demand clip", error))?;
				count += 1;
				Ok(())
			},
		)?;
	}
	if count == 0 {
		return Err(Error::data_loss("demand archives carry no wav clips"));
	}
	envs.sort();

	// env indices written above used insertion order; rewrite the
	// index against the sorted list so envs.txt and matrix ids agree.
	let mut sorted_index = String::new();
	for line in index.lines() {
		let Some((stem, fields)) = line.split_once(',') else {
			return Err(Error::data_loss("demand index row is malformed"));
		};
		let env = stem.split('/').next().unwrap_or(stem);
		let env_index = envs
			.iter()
			.position(|name| name == env)
			.ok_or_else(|| Error::data_loss("demand index row has unknown env"))?;
		let rest = fields.split(',').skip(1).collect::<Vec<_>>().join(",");
		sorted_index.push_str(&format!("{stem},{env_index},{rest}\n"));
	}

	std::fs::write(staging.join("index.csv"), sorted_index)
		.map_err(|error| Error::io("write demand index", error))?;
	std::fs::write(staging.join("envs.txt"), format!("{}\n", envs.join("\n")))
		.map_err(|error| Error::io("write demand env list", error))?;
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("rename demand extract", error))?;
	Ok(())
}
