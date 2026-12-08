//! TAU Urban Acoustic Scenes 2020 Mobile development corpus as a
//! lazy [`oa::data::Dataset`].
//!
//! The `TAU-urban-acoustic-scenes-2020-mobile-development.audio.*.zip`
//! members and `…-meta.zip` are materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `tau_urban/1.0.0`. First load streams every audio zip to land
//! `extracted/wav/<file>.wav` and writes `extracted/index.csv`
//! (`file,scene,device,length`) plus `scenes.txt` and `devices.txt`
//! listing the label domains in sorted order, joined against the
//! upstream `meta.csv`. Only `[N]` F32 scene, device, and
//! sample-count matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, T]` F32
//! mono waveform through [`oa::audio`].
//!
//! The corpus carries no official split in this pack (upstream fold
//! lists live in `meta.zip`; the ten scene classes and nine device
//! ids — real device `a` and simulated `b`/`c`/`s1`-`s6` — carry the membership
//! a consumer partitions on). Licensed for non-commercial research
//! use only by Tampere University.

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "tau_urban.gen.rs"]
mod generated;

pub(crate) use generated::TAU_URBAN_PACK;
pub use generated::{SAMPLE_RATE, TauUrbanConfig};

const PACK_DIR: &str = "tau_urban/1.0.0";
const META_MEMBER: &str = "TAU-urban-acoustic-scenes-2020-mobile-development.meta.zip";

/// TAU Urban Acoustic Scenes 2020 Mobile: ~23h of 10-second mono
/// urban recordings across 10 scene classes and 9 recording devices,
/// 44.1 kHz mono PCM24.
///
/// `get_item` lazily decodes a `[1, T]` F32 mono waveform at
/// [`SAMPLE_RATE`] Hz; `scenes()` is the resident `[N]` F32 scene
/// index into [`scene_names`](Self::scene_names), `devices()` the
/// `[N]` device index into [`device_names`](Self::device_names), and
/// `lengths()` the `[N]` sample counts.
pub struct TauUrban {
	scenes: Matrix,
	devices: Matrix,
	lengths: Matrix,
	clips: Vec<String>,
	scene_names: Vec<String>,
	device_names: Vec<String>,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl TauUrban {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, zip decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &TauUrbanConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &TauUrbanConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&TAU_URBAN_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archives(&dir, &extracted)?;
		}

		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read tau_urban index", error))?;
		let rows = crate::core::csv::parse("tau_urban", &index)?;
		let mut scenes = Vec::with_capacity(rows.len());
		let mut devices = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			if record.len() != 4 {
				return Err(Error::data_loss(format!(
					"tau_urban index row {row} has {} fields, expected 4",
					record.len()
				)));
			}
			for (column, out) in [
				(&record[1], &mut scenes),
				(&record[2], &mut devices),
				(&record[3], &mut lengths),
			] {
				out.push(column.parse::<f32>().map_err(|_| {
					Error::data_loss(format!("tau_urban index row {row} field is not numeric"))
				})?);
			}
		}
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "scenes",
					shape: vec![scenes.len()],
					values: scenes,
				},
				MatrixData {
					name: "devices",
					shape: vec![devices.len()],
					values: devices,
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
		config: &TauUrbanConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read tau_urban index", error))?;
		let rows = crate::core::csv::parse("tau_urban", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		Ok(Self {
			scenes: decoded.upload("scenes", engine)?,
			devices: decoded.upload("devices", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			clips,
			scene_names: read_lines(&extracted, "scenes.txt")?,
			device_names: read_lines(&extracted, "devices.txt")?,
			wav_dir: extracted.join("wav"),
			engine: engine.clone(),
		})
	}

	/// Resident `[N]` F32 scene indices into
	/// [`scene_names`](Self::scene_names).
	#[must_use]
	pub fn scenes(&self) -> &Matrix {
		&self.scenes
	}

	/// Resident `[N]` F32 device indices into
	/// [`device_names`](Self::device_names): `a` = real device,
	/// `b`/`c`/`s1`-`s6` = simulated devices.
	#[must_use]
	pub fn devices(&self) -> &Matrix {
		&self.devices
	}

	/// Resident `[N]` F32 per-clip sample counts for length bucketing.
	#[must_use]
	pub fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Scene class names ordered by scene index.
	#[must_use]
	pub fn scene_names(&self) -> &[String] {
		&self.scene_names
	}

	/// Device ids ordered by device index.
	#[must_use]
	pub fn device_names(&self) -> &[String] {
		&self.device_names
	}

	/// Clip basename (no `.wav`) for `index`, or `out_of_range`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn clip_id(&self, index: i64) -> Result<&String> {
		if index < 0 || index as usize >= self.clips.len() {
			return Err(Error::out_of_range(format!(
				"tau_urban clip index {index} out of range 0..{}",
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
				"tau_urban clip {file} is not {SAMPLE_RATE} Hz mono WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for TauUrban {
	fn len(&self) -> i64 {
		i64::try_from(self.clips.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.waveform(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.get_item(index)?;
		let y = matrix::slice(&self.scenes, 0, index, index + 1)?;
		Ok(Sample::new_with_label(x, y))
	}
}

/// Read one `extracted/<name>` line-per-entry list.
fn read_lines(extracted: &std::path::Path, name: &str) -> Result<Vec<String>> {
	let data =
		std::fs::read(extracted.join(name)).map_err(|error| Error::io("read tau_urban list", error))?;
	let text =
		String::from_utf8(data).map_err(|_| Error::data_loss("tau_urban list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Read `meta.csv` inside the meta zip: `filename,scene_label,
/// identifier,source_label` → `basename → (scene, device)`.
fn read_meta(dir: &std::path::Path) -> Result<Vec<(String, String, String)>> {
	let mut meta = Vec::new();
	extract::walk_zip_file(
		&dir.join(META_MEMBER),
		|name| name.ends_with("/meta.csv"),
		|_name, data| {
			let text = String::from_utf8(data.to_vec())
				.map_err(|_| Error::data_loss("tau_urban meta.csv is not valid UTF-8"))?;
			for (row, line) in text.lines().enumerate() {
				if row == 0 {
					continue;
				}
				let fields: Vec<&str> = line.split('\t').collect();
				if fields.len() < 4 {
					return Err(Error::data_loss(format!(
						"tau_urban meta.csv row {row} has {} fields, expected 4",
						fields.len()
					)));
				}
				let basename = fields[0]
					.rsplit('/')
					.next()
					.unwrap_or(fields[0])
					.strip_suffix(".wav")
					.unwrap_or(fields[0]);
				meta.push((
					basename.to_owned(),
					fields[1].to_owned(),
					fields[3].to_owned(),
				));
			}
			Ok(())
		},
	)?;
	if meta.is_empty() {
		return Err(Error::data_loss("tau_urban meta.csv carries no rows"));
	}
	Ok(meta)
}

/// Materialize `extracted/index.csv`, `scenes.txt`, `devices.txt`, and
/// `extracted/wav/<file>.wav` from the verified member zips.
/// Idempotent: the caller only enters when `index.csv` is absent.
fn extract_archives(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear tau_urban partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create tau_urban wav dir", error))?;

	let meta = read_meta(dir)?;
	let mut scenes: Vec<String> = meta.iter().map(|row| row.1.clone()).collect();
	let mut devices: Vec<String> = meta.iter().map(|row| row.2.clone()).collect();
	scenes.sort();
	scenes.dedup();
	devices.sort();
	devices.dedup();

	let mut index = String::new();
	let mut count = 0_usize;
	for file in TAU_URBAN_PACK.files {
		if file.name == META_MEMBER || !file.name.contains(".audio.") {
			continue;
		}
		let zip_path = dir.join(file.name);
		extract::walk_zip_file(
			&zip_path,
			|_| true,
			|name, data| {
				// <dataset>/audio/<file>.wav
				let Some(rest) = name.split("/audio/").nth(1) else {
					return Ok(());
				};
				if !rest.ends_with(".wav") || rest.contains('/') {
					return Ok(());
				}
				let stem = rest.strip_suffix(".wav").unwrap_or(rest);
				let parsed = wav::parse(data)?;
				if parsed.sample_rate != SAMPLE_RATE as u32
					|| parsed.channels != 1
					|| parsed.bits_per_sample != 24
					|| parsed.format != 1
				{
					return Err(Error::data_loss(format!(
						"tau_urban clip {name} is {} Hz x {} x {}-bit format {}, expected {SAMPLE_RATE} Hz mono PCM24",
						parsed.sample_rate, parsed.channels, parsed.bits_per_sample, parsed.format
					)));
				}
				let samples = parsed.pcm.len() / 3;
				let Some((_, scene, device)) = meta.iter().find(|row| row.0 == stem) else {
					return Err(Error::data_loss(format!(
						"tau_urban clip {name} has no meta.csv row"
					)));
				};
				let scene_index = scenes
					.iter()
					.position(|name| name == scene)
					.ok_or_else(|| Error::data_loss("tau_urban index has unknown scene"))?;
				let device_index = devices
					.iter()
					.position(|name| name == device)
					.ok_or_else(|| Error::data_loss("tau_urban index has unknown device"))?;
				index.push_str(&format!("{stem},{scene_index},{device_index},{samples}\n"));
				std::fs::write(staging.join("wav").join(rest), data)
					.map_err(|error| Error::io("write tau_urban clip", error))?;
				count += 1;
				Ok(())
			},
		)?;
	}
	if count == 0 {
		return Err(Error::data_loss("tau_urban archives carry no wav clips"));
	}

	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write tau_urban index", error))?;
	std::fs::write(
		staging.join("scenes.txt"),
		format!("{}\n", scenes.join("\n")),
	)
	.map_err(|error| Error::io("write tau_urban scene list", error))?;
	std::fs::write(
		staging.join("devices.txt"),
		format!("{}\n", devices.join("\n")),
	)
	.map_err(|error| Error::io("write tau_urban device list", error))?;
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("rename tau_urban extract", error))?;
	Ok(())
}
