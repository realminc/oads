//! OpenSLR SLR26 simulated room impulse responses as a lazy
//! [`oa::data::Dataset`].
//!
//! `sim_rir_8k.zip` and `sim_rir_16k.zip` are materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `sim_rir/1.0.0`. First load streams both archives to land clips
//! under `extracted/wav/<rate>/<room>/<file>` and writes
//! `extracted/index.csv` (`rate/room/file,room,rate,length`) plus
//! `rooms.txt` listing the room categories in index order. Only `[N]`
//! F32 room, sample-rate, and sample-count matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[1, T]` F32
//! mono waveform through [`oa::audio`].
//!
//! The corpus carries no official split; `rooms()` (0 = largeroom,
//! 1 = mediumroom, 2 = smallroom in sorted order) and
//! `sample_rates()` (8000 or 16000) carry the membership a consumer
//! partitions on — for example holding a whole room category out for
//! unseen-room evaluation. These are image-method simulated RIRs,
//! complementary to the measured real rooms in `rirs_noises`.
//! Licensed Apache-2.0.

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "sim_rir.gen.rs"]
mod generated;

pub(crate) use generated::SIM_RIR_PACK;
pub use generated::SimRirConfig;

const PACK_DIR: &str = "sim_rir/1.0.0";

/// OpenSLR SLR26: ~60k image-method simulated room impulse
/// responses per rate over small, medium, and large room sets,
/// mono PCM16 WAV at 8 and 16 kHz.
///
/// `get_item` lazily decodes a `[1, T]` F32 mono waveform;
/// `rooms()` is the resident `[N]` F32 room-category index into
/// [`room_names`](Self::room_names), `sample_rates()` the `[N]`
/// recording rate, and `lengths()` the `[N]` sample counts.
pub struct SimRir {
	rooms: Matrix,
	sample_rates: Matrix,
	lengths: Matrix,
	clips: Vec<String>,
	room_names: Vec<String>,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl SimRir {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, zip decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &SimRirConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &SimRirConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&SIM_RIR_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archives(&dir, &extracted)?;
		}

		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read sim_rir index", error))?;
		let rows = crate::core::csv::parse("sim_rir", &index)?;
		let mut rooms = Vec::with_capacity(rows.len());
		let mut sample_rates = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			if record.len() != 4 {
				return Err(Error::data_loss(format!(
					"sim_rir index row {row} has {} fields, expected 4",
					record.len()
				)));
			}
			for (column, out) in [
				(&record[1], &mut rooms),
				(&record[2], &mut sample_rates),
				(&record[3], &mut lengths),
			] {
				out.push(column.parse::<f32>().map_err(|_| {
					Error::data_loss(format!("sim_rir index row {row} field is not numeric"))
				})?);
			}
		}
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "rooms",
					shape: vec![rooms.len()],
					values: rooms,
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
		config: &SimRirConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read sim_rir index", error))?;
		let rows = crate::core::csv::parse("sim_rir", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		Ok(Self {
			rooms: decoded.upload("rooms", engine)?,
			sample_rates: decoded.upload("sample_rates", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			clips,
			room_names: read_lines(&extracted, "rooms.txt")?,
			wav_dir: extracted.join("wav"),
			engine: engine.clone(),
		})
	}

	/// Resident `[N]` F32 room-category indices into
	/// [`room_names`](Self::room_names).
	#[must_use]
	pub fn rooms(&self) -> &Matrix {
		&self.rooms
	}

	/// Resident `[N]` F32 recording rates (8000 or 16000).
	#[must_use]
	pub fn sample_rates(&self) -> &Matrix {
		&self.sample_rates
	}

	/// Resident `[N]` F32 per-clip sample counts for length bucketing.
	#[must_use]
	pub fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// Room category names ordered by room index.
	#[must_use]
	pub fn room_names(&self) -> &[String] {
		&self.room_names
	}

	/// `<rate>/<room>/<file>` clip id for `index`, or `out_of_range`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn clip_id(&self, index: i64) -> Result<&String> {
		if index < 0 || index as usize >= self.clips.len() {
			return Err(Error::out_of_range(format!(
				"sim_rir clip index {index} out of range 0..{}",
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
				"sim_rir clip {file} is not mono WAV"
			)));
		}
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for SimRir {
	fn len(&self) -> i64 {
		i64::try_from(self.clips.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.waveform(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.get_item(index)?;
		let y = matrix::slice(&self.rooms, 0, index, index + 1)?;
		Ok(Sample::new_with_label(x, y))
	}
}

/// Read one `extracted/<name>` line-per-entry list.
fn read_lines(extracted: &std::path::Path, name: &str) -> Result<Vec<String>> {
	let data =
		std::fs::read(extracted.join(name)).map_err(|error| Error::io("read sim_rir list", error))?;
	let text =
		String::from_utf8(data).map_err(|_| Error::data_loss("sim_rir list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Materialize `extracted/index.csv`, `rooms.txt`, and
/// `extracted/wav/<rate>/<room>/<file>.wav` from the verified member
/// zips. Idempotent: the caller only enters when `index.csv` is
/// absent.
fn extract_archives(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear sim_rir partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create sim_rir wav dir", error))?;

	let mut index = String::new();
	let mut rooms: Vec<String> = Vec::new();
	let mut count = 0_usize;
	for file in SIM_RIR_PACK.files {
		// sim_rir_<rate>.zip → simulated_rirs_<rate>/<room>/<dir>/<file>.wav
		let Some(rate) = file
			.name
			.strip_prefix("sim_rir_")
			.and_then(|stem| stem.strip_suffix(".zip"))
		else {
			return Err(Error::data_loss(format!(
				"sim_rir member {} does not match sim_rir_<rate>.zip",
				file.name
			)));
		};
		let prefix = format!("simulated_rirs_{rate}/");
		let zip_path = dir.join(file.name);
		extract::walk_zip_file(
			&zip_path,
			|_| true,
			|name, data| {
				let Some(rest) = name.strip_prefix(&prefix) else {
					return Ok(());
				};
				if !rest.ends_with(".wav") {
					return Ok(());
				}
				let mut parts = rest.split('/');
				let (Some(room), Some(_dir), Some(file)) = (parts.next(), parts.next(), parts.next())
				else {
					return Err(Error::data_loss(format!(
						"sim_rir member {name} does not match <room>/<roomdir>/<file>.wav"
					)));
				};
				if parts.next().is_some() {
					return Err(Error::data_loss(format!(
						"sim_rir member {name} nests deeper than <room>/<roomdir>/<file>.wav"
					)));
				}
				let parsed = wav::parse(data)?;
				if parsed.channels != 1 || parsed.bits_per_sample != 16 || parsed.format != 1 {
					return Err(Error::data_loss(format!(
						"sim_rir clip {name} is {} Hz x {} x {}-bit format {}, expected mono PCM16",
						parsed.sample_rate, parsed.channels, parsed.bits_per_sample, parsed.format
					)));
				}
				let samples = parsed.pcm.len() / 2;
				let room_index = match rooms.iter().position(|name| name == room) {
					Some(index) => index,
					None => {
						rooms.push(room.to_owned());
						rooms.len() - 1
					}
				};
				let clip_stem = file.strip_suffix(".wav").unwrap_or(file);
				index.push_str(&format!(
					"{rate}/{room}/{clip_stem},{room_index},{},{samples}\n",
					parsed.sample_rate
				));
				let out_dir = staging.join("wav").join(rate).join(room);
				std::fs::create_dir_all(&out_dir)
					.map_err(|error| Error::io("create sim_rir room dir", error))?;
				std::fs::write(out_dir.join(file), data)
					.map_err(|error| Error::io("write sim_rir clip", error))?;
				count += 1;
				Ok(())
			},
		)?;
	}
	if count == 0 {
		return Err(Error::data_loss("sim_rir archives carry no wav clips"));
	}
	rooms.sort();

	let mut sorted_index = String::new();
	for line in index.lines() {
		let Some((stem, fields)) = line.split_once(',') else {
			return Err(Error::data_loss("sim_rir index row is malformed"));
		};
		let room = stem.split('/').nth(1).unwrap_or(stem);
		let room_index = rooms
			.iter()
			.position(|name| name == room)
			.ok_or_else(|| Error::data_loss("sim_rir index row has unknown room"))?;
		let rest = fields.split(',').skip(1).collect::<Vec<_>>().join(",");
		sorted_index.push_str(&format!("{stem},{room_index},{rest}\n"));
	}

	std::fs::write(staging.join("index.csv"), sorted_index)
		.map_err(|error| Error::io("write sim_rir index", error))?;
	std::fs::write(staging.join("rooms.txt"), format!("{}\n", rooms.join("\n")))
		.map_err(|error| Error::io("write sim_rir room list", error))?;
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("rename sim_rir extract", error))?;
	Ok(())
}
