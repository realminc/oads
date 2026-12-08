//! FSD50K Freesound sound-event corpus as a lazy
//! [`oa::data::Dataset`].
//!
//! `FSD50K.dev_audio.{zip,z01..z05}`, `FSD50K.eval_audio.{zip,z01}`,
//! `FSD50K.ground_truth.zip`, and `FSD50K.metadata.zip` are
//! materialized through [`ensure_pack`](crate::core::pack::ensure_pack)
//! under `fsd50k/1.0.0`. First load walks each split-archive family
//! as one contiguous multi-disk stream to land
//! `extracted/wav/<split>/<fname>.wav`, and writes
//! `extracted/index.csv`
//! (`fname,split,license,channels,rate,length,tags`) plus
//! `licenses.txt` listing the per-clip license domains in index
//! order. Only `[N]` F32 split, license, channel, sample-rate, and
//! sample-count matrices are resident;
//! [`oa::data::Dataset::get_item`] lazily decodes one `[C, T]` F32
//! waveform through [`oa::audio`]; [`Fsd50k::tags`] parses the
//! AudioSet label list for one clip on demand.
//!
//! `splits()` carries the upstream partition: 0 = dev-train
//! (36,796), 1 = dev-val (4,170), 2 = eval (10,231). `licenses()` is
//! the per-clip license index — FSD50K is a mixed-license corpus
//! (~57% CC0, ~28% CC BY, remainder CC BY-NC and CC Sampling+), so a
//! consumer staging a commercial-clean pool filters on this column.
//! Licensed per-clip under mixed CC terms; see
//! `license/fsd50k/provenance.txt`.

use std::path::PathBuf;

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::pack::{self, FetchProgress};
use crate::core::{extract, wav};

#[path = "fsd50k.gen.rs"]
mod generated;

pub(crate) use generated::FSD50K_PACK;
pub use generated::Fsd50kConfig;

const PACK_DIR: &str = "fsd50k/1.0.0";
const GT_MEMBER: &str = "FSD50K.ground_truth.zip";
const META_MEMBER: &str = "FSD50K.metadata.zip";
const DEV_PARTS: [&str; 6] = [
	"FSD50K.dev_audio.z01",
	"FSD50K.dev_audio.z02",
	"FSD50K.dev_audio.z03",
	"FSD50K.dev_audio.z04",
	"FSD50K.dev_audio.z05",
	"FSD50K.dev_audio.zip",
];
const EVAL_PARTS: [&str; 2] = ["FSD50K.eval_audio.z01", "FSD50K.eval_audio.zip"];

/// FSD50K: ~51k Freesound clips labeled with the AudioSet ontology,
/// 44.1 kHz PCM WAV of varying channel count.
///
/// `get_item` lazily decodes a `[C, T]` F32 waveform (`channels()`
/// is the per-clip channel count); `splits()` is the resident `[N]`
/// F32 partition index (0 = train, 1 = val, 2 = eval), `licenses()`
/// the `[N]` license index into [`license_names`](Self::license_names),
/// and `lengths()` the `[N]` sample counts.
pub struct Fsd50k {
	splits: Matrix,
	licenses: Matrix,
	lengths: Matrix,
	clips: Vec<String>,
	license_names: Vec<String>,
	wav_dir: PathBuf,
	engine: Runtime,
}

impl Fsd50k {
	/// Fetch, verify, extract, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, zip decode errors, WAV
	/// header errors, and I/O errors while materializing the extracted
	/// clip cache.
	pub fn decode(config: &Fsd50kConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled`
	/// when `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &Fsd50kConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&FSD50K_PACK, &root, progress)?;
		let extracted = dir.join("extracted");
		if !extracted.join("index.csv").exists() {
			extract_archives(&dir, &extracted)?;
		}

		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read fsd50k index", error))?;
		let rows = crate::core::csv::parse("fsd50k", &index)?;
		let mut splits = Vec::with_capacity(rows.len());
		let mut licenses = Vec::with_capacity(rows.len());
		let mut lengths = Vec::with_capacity(rows.len());
		for (row, record) in rows.iter().enumerate() {
			if record.len() != 7 {
				return Err(Error::data_loss(format!(
					"fsd50k index row {row} has {} fields, expected 7",
					record.len()
				)));
			}
			for (column, out) in [
				(&record[1], &mut splits),
				(&record[2], &mut licenses),
				(&record[5], &mut lengths),
			] {
				out.push(
					column.parse::<f32>().map_err(|_| {
						Error::data_loss(format!("fsd50k index row {row} field is not numeric"))
					})?,
				);
			}
		}
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "splits",
					shape: vec![splits.len()],
					values: splits,
				},
				MatrixData {
					name: "licenses",
					shape: vec![licenses.len()],
					values: licenses,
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
		config: &Fsd50kConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let decoded = Self::decode_with_progress(config, progress)?;
		let extracted = root.join(PACK_DIR).join("extracted");
		let index = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read fsd50k index", error))?;
		let rows = crate::core::csv::parse("fsd50k", &index)?;
		let clips = rows.iter().map(|record| record[0].clone()).collect();
		Ok(Self {
			splits: decoded.upload("splits", engine)?,
			licenses: decoded.upload("licenses", engine)?,
			lengths: decoded.upload("lengths", engine)?,
			clips,
			license_names: read_lines(&extracted, "licenses.txt")?,
			wav_dir: extracted.join("wav"),
			engine: engine.clone(),
		})
	}

	/// Resident `[N]` F32 split indices: 0 = train, 1 = val, 2 = eval.
	#[must_use]
	pub fn splits(&self) -> &Matrix {
		&self.splits
	}

	/// Resident `[N]` F32 per-clip license indices into
	/// [`license_names`](Self::license_names).
	#[must_use]
	pub fn licenses(&self) -> &Matrix {
		&self.licenses
	}

	/// Resident `[N]` F32 per-clip sample counts for length bucketing.
	#[must_use]
	pub fn lengths(&self) -> &Matrix {
		&self.lengths
	}

	/// License names ordered by license index (for example `CC0-1.0`,
	/// `CC-BY-3.0`, `CC-BY-NC-3.0`, `CC-Sampling+-1.0`).
	#[must_use]
	pub fn license_names(&self) -> &[String] {
		&self.license_names
	}

	/// `<split>/<fname>` clip id for `index`, or `out_of_range`.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn clip_id(&self, index: i64) -> Result<&String> {
		if index < 0 || index as usize >= self.clips.len() {
			return Err(Error::out_of_range(format!(
				"fsd50k clip index {index} out of range 0..{}",
				self.clips.len()
			)));
		}
		Ok(&self.clips[index as usize])
	}

	/// AudioSet ontology labels for clip `index`, parsed from the
	/// resident index.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside `0..len()`.
	pub fn tags(&self, index: i64) -> Result<Vec<String>> {
		let _ = self.clip_id(index)?;
		let extracted = self.wav_dir.parent().unwrap_or(self.wav_dir.as_path());
		let bytes = std::fs::read(extracted.join("index.csv"))
			.map_err(|error| Error::io("read fsd50k index", error))?;
		let rows = crate::core::csv::parse("fsd50k", &bytes)?;
		Ok(
			rows[index as usize][6]
				.split('|')
				.map(str::to_owned)
				.collect(),
		)
	}

	/// Lazily decode clip `index` to a `[C, T]` F32 waveform on the
	/// owning engine.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an out-of-range index and the
	/// [`oa::audio::decode_file_on`] errors when the extracted clip is
	/// not WAV.
	pub fn waveform(&self, index: i64) -> Result<Matrix> {
		let file = self.clip_id(index)?;
		let audio = oa::audio::decode_file_on(&self.engine, self.wav_dir.join(format!("{file}.wav")))?;
		Ok(audio.as_matrix().clone())
	}
}

impl Dataset for Fsd50k {
	fn len(&self) -> i64 {
		i64::try_from(self.clips.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.waveform(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.get_item(index)?;
		let y = matrix::slice(&self.splits, 0, index, index + 1)?;
		Ok(Sample::new_with_label(x, y))
	}
}

/// Read one `extracted/<name>` line-per-entry list.
fn read_lines(extracted: &std::path::Path, name: &str) -> Result<Vec<String>> {
	let data =
		std::fs::read(extracted.join(name)).map_err(|error| Error::io("read fsd50k list", error))?;
	let text =
		String::from_utf8(data).map_err(|_| Error::data_loss("fsd50k list is not valid UTF-8"))?;
	Ok(text.lines().map(str::to_owned).collect())
}

/// Freesound license URL → stable short name.
fn license_name(url: &str) -> &'static str {
	match url {
		"http://creativecommons.org/publicdomain/zero/1.0/" => "CC0-1.0",
		"http://creativecommons.org/licenses/by/3.0/" => "CC-BY-3.0",
		"http://creativecommons.org/licenses/by-nc/3.0/" => "CC-BY-NC-3.0",
		"http://creativecommons.org/licenses/sampling+/1.0/" => "CC-Sampling+-1.0",
		_ => "other",
	}
}

/// `fname → (labels, split-name)` from `FSD50K.ground_truth/<csv>`.
fn read_ground_truth(
	dir: &std::path::Path,
	member: &str,
) -> Result<std::collections::HashMap<String, (Vec<String>, String)>> {
	let mut out = std::collections::HashMap::new();
	extract::walk_zip_file(
		&dir.join(GT_MEMBER),
		|name| name.ends_with(member),
		|_name, data| {
			let text = String::from_utf8(data.to_vec())
				.map_err(|_| Error::data_loss("fsd50k ground truth is not valid UTF-8"))?;
			let mut lines = text.lines();
			let header = lines.next().unwrap_or("");
			let has_split = header.ends_with(",split");
			for line in lines {
				// fname,"label,list","/m/... ,/m/..."[,split]
				let fname = line.split(',').next().unwrap_or("").to_owned();
				let split = if has_split {
					line.rsplit(',').next().unwrap_or("train").to_owned()
				} else {
					"eval".to_owned()
				};
				let mut labels = Vec::new();
				if let (Some(start), Some(end)) = (line.find('"'), line.rfind('"'))
					&& end > start
				{
					labels = line[start + 1..end].split(',').map(str::to_owned).collect();
				}
				out.insert(fname, (labels, split));
			}
			Ok(())
		},
	)?;
	Ok(out)
}

/// `fname → license-url` from `FSD50K.metadata/<json>`.
fn read_clip_licenses(
	dir: &std::path::Path,
	member: &str,
) -> Result<std::collections::HashMap<String, String>> {
	let mut out = std::collections::HashMap::new();
	extract::walk_zip_file(
		&dir.join(META_MEMBER),
		|name| name.ends_with(member),
		|_name, data| {
			let parsed: serde_json::Value = serde_json::from_slice(data).map_err(|error| {
				Error::data_loss(format!("fsd50k clip info is not valid JSON: {error}"))
			})?;
			let Some(map) = parsed.as_object() else {
				return Err(Error::data_loss("fsd50k clip info root is not an object"));
			};
			for (fname, info) in map {
				if let Some(url) = info.get("license").and_then(|v| v.as_str()) {
					out.insert(fname.clone(), url.to_owned());
				}
			}
			Ok(())
		},
	)?;
	Ok(out)
}

/// Materialize `extracted/index.csv`, `licenses.txt`, and
/// `extracted/wav/<split>/<fname>.wav` from the verified members.
/// Idempotent: the caller only enters when `index.csv` is absent.
fn extract_archives(dir: &std::path::Path, extracted: &std::path::Path) -> Result<()> {
	let staging = extracted.with_extension("partial");
	if staging.exists() {
		std::fs::remove_dir_all(&staging)
			.map_err(|error| Error::io("clear fsd50k partial extract", error))?;
	}
	std::fs::create_dir_all(staging.join("wav"))
		.map_err(|error| Error::io("create fsd50k wav dir", error))?;

	let dev_gt = read_ground_truth(dir, "dev.csv")?;
	let eval_gt = read_ground_truth(dir, "eval.csv")?;
	let dev_lic = read_clip_licenses(dir, "dev_clips_info_FSD50K.json")?;
	let eval_lic = read_clip_licenses(dir, "eval_clips_info_FSD50K.json")?;

	let mut index = String::new();
	let mut licenses: Vec<String> = Vec::new();
	for (split_dir, parts, gt, lic) in [
		("dev", DEV_PARTS.as_slice(), dev_gt, dev_lic),
		("eval", EVAL_PARTS.as_slice(), eval_gt, eval_lic),
	] {
		let parts: Vec<PathBuf> = parts.iter().map(|part| dir.join(part)).collect();
		extract::walk_zip_split(
			&parts,
			|_| true,
			|name, data| {
				let Some(fname) = name
					.strip_prefix(&format!("FSD50K.{split_dir}_audio/"))
					.and_then(|stem| stem.strip_suffix(".wav"))
				else {
					return Ok(());
				};
				let parsed = wav::parse(data)?;
				if parsed.bits_per_sample != 16 || parsed.format != 1 {
					return Err(Error::data_loss(format!(
						"fsd50k clip {name} is {}-bit format {}, expected PCM16",
						parsed.bits_per_sample, parsed.format
					)));
				}
				let frame = usize::from(parsed.channels) * 2;
				let samples = parsed.pcm.len() / frame;
				let (labels, split_name) = gt
					.get(fname)
					.map(|(l, s)| (l.clone(), s.clone()))
					.unwrap_or_else(|| (Vec::new(), split_dir.to_owned()));
				let split_index = match split_name.as_str() {
					"train" => 0_usize,
					"val" => 1,
					_ => 2,
				};
				let license = lic
					.get(fname)
					.map(|url| license_name(url))
					.unwrap_or("other");
				let license_index = match licenses.iter().position(|name| name == license) {
					Some(index) => index,
					None => {
						licenses.push(license.to_owned());
						licenses.len() - 1
					}
				};
				index.push_str(&format!(
					"{split_dir}/{fname},{split_index},{license_index},{},{},{},{}\n",
					parsed.channels,
					parsed.sample_rate,
					samples,
					labels.join("|")
				));
				let out_dir = staging.join("wav").join(split_dir);
				std::fs::create_dir_all(&out_dir)
					.map_err(|error| Error::io("create fsd50k split dir", error))?;
				std::fs::write(out_dir.join(format!("{fname}.wav")), data)
					.map_err(|error| Error::io("write fsd50k clip", error))?;
				Ok(())
			},
		)?;
	}
	if index.is_empty() {
		return Err(Error::data_loss("fsd50k archives carry no wav clips"));
	}
	// licenses.txt lists names in assignment order — the same order the
	// index's license indices were written in, so the ids already agree.
	std::fs::write(staging.join("index.csv"), index)
		.map_err(|error| Error::io("write fsd50k index", error))?;
	std::fs::write(
		staging.join("licenses.txt"),
		format!("{}\n", licenses.join("\n")),
	)
	.map_err(|error| Error::io("write fsd50k license list", error))?;
	std::fs::rename(&staging, extracted)
		.map_err(|error| Error::io("rename fsd50k extract", error))?;
	Ok(())
}
