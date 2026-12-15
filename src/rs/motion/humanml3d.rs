//! Shared decode for the HumanML3D corpus layout.
//!
//! CombatMotion, HumanML3D, and KIT-ML packs ship the same member layout:
//! `new_joint_vecs/<id>.npy` `[T, F]` F32 feature rows,
//! `new_joints/<id>.npy` `[T, J, 3]` F32 positions, `texts/<id>.txt`
//! `caption#tagged#t0#t1` lines, `Mean.npy`/`Std.npy` `[F]` statistics,
//! and `<split>.txt` clip-ID lists. Members may sit under one top-level
//! archive directory; classification keys on path segments, not depth.

use std::collections::BTreeMap;
use std::path::Path;

use oa::{Error, Result};

use crate::core::extract;
use crate::core::npy;

/// One `texts/<id>.txt` line: caption text, POS-tagged form, and the
/// optional partial-clip time range in seconds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Caption {
	/// Natural-language caption text before the first `#`.
	pub text: String,
	/// `word/TAG` annotation between the first and second `#`; empty when
	/// the line carries no tagged field.
	pub tagged: String,
	/// `(start, end)` seconds when the line carries a usable range; `0.0#0.0`
	/// decodes as `None`, matching the SDK convention.
	pub range_seconds: Option<(f32, f32)>,
}

/// One decoded clip: raw feature rows, joint rows, and captions.
#[derive(Debug)]
pub(crate) struct Clip {
	/// Clip identifier shared by the three member directories.
	pub id: String,
	/// Frame count; equal to the first axis of both motion members.
	pub frames: usize,
	/// `[T, F]` row-major feature payload from `new_joint_vecs`.
	pub features: Vec<f32>,
	/// `[T, J * 3]` row-major joint payload from `new_joints`.
	pub joints: Vec<f32>,
	/// Caption lines from `texts/<id>.txt`; empty when the member is absent.
	pub captions: Vec<Caption>,
	/// Membership in the four upstream split files, in caller order.
	pub splits: [bool; 4],
}

/// A decoded HumanML3D-layout corpus slice: the clips admitted by one
/// split file, in that file's order, plus the shared statistics.
#[derive(Debug)]
pub(crate) struct Corpus {
	/// Admitted clips in split-file order.
	pub clips: Vec<Clip>,
	/// `[F]` `Mean.npy` row.
	pub mean: Vec<f32>,
	/// `[F]` `Std.npy` row.
	pub standard_deviation: Vec<f32>,
	/// Total admitted frame count across `clips`.
	pub total_frames: usize,
}

/// Split-file stems in corpus order; also the `splits` mask column order
/// on [`Clip`].
pub(crate) const SPLIT_STEMS: [&str; 4] = ["train", "val", "test", "train_val"];

enum Member<'a> {
	Vec(&'a str),
	Joints(&'a str),
	Texts(&'a str),
	Mean,
	Std,
	Split(usize),
	Skip,
}

fn classify<'a>(name: &'a str, split_stems: &[&str; 4]) -> Member<'a> {
	let name = name.strip_prefix("./").unwrap_or(name);
	let segments = name.split('/').collect::<Vec<_>>();
	let base = segments.last().copied().unwrap_or_default();
	let stem = base
		.rsplit_once('.')
		.map(|(stem, _)| stem)
		.unwrap_or_default();
	if segments.len() >= 2 {
		match segments[segments.len() - 2] {
			"new_joint_vecs" if base.ends_with(".npy") => return Member::Vec(stem),
			"new_joints" if base.ends_with(".npy") => return Member::Joints(stem),
			"texts" if base.ends_with(".txt") => return Member::Texts(stem),
			_ => {}
		}
	}
	match base {
		"Mean.npy" => Member::Mean,
		"Std.npy" => Member::Std,
		_ => split_stems
			.iter()
			.position(|split| *split == stem)
			.map(Member::Split)
			.unwrap_or(Member::Skip),
	}
}

fn npy_f32(pack: &str, member: &str, bytes: &[u8]) -> Result<(Vec<usize>, Vec<f32>)> {
	let file = npy::read(pack, bytes)?;
	if file.dtype != npy::NpyDtype::F32 {
		return Err(Error::data_loss(format!(
			"{pack} member '{member}' is not an F32 npy array"
		)));
	}
	let values = file.read_f32(pack)?;
	Ok((file.shape, values))
}

fn read_stat(
	pack: &str,
	stats: &mut BTreeMap<String, Vec<f32>>,
	name: &str,
	data: &[u8],
	feature_dim: usize,
) -> Result<()> {
	let (shape, values) = npy_f32(pack, name, data)?;
	if shape != [feature_dim] {
		return Err(Error::data_loss(format!(
			"{pack} member '{name}' shape {shape:?} is not [{feature_dim}]"
		)));
	}
	stats.insert(name.rsplit('/').next().unwrap_or(name).to_owned(), values);
	Ok(())
}

fn read_split_ids(data: &[u8], pack: &str, name: &str) -> Result<Vec<String>> {
	let text = std::str::from_utf8(data)
		.map_err(|_| Error::data_loss(format!("{pack} member '{name}' is not UTF-8")))?;
	Ok(
		text
			.lines()
			.map(str::trim_end)
			.filter(|line| !line.is_empty())
			.map(str::to_owned)
			.collect(),
	)
}

fn read_captions(pack: &str, name: &str, data: &[u8]) -> Result<Vec<Caption>> {
	let text = std::str::from_utf8(data)
		.map_err(|_| Error::data_loss(format!("{pack} member '{name}' is not UTF-8")))?;
	Ok(
		text
			.lines()
			.filter(|line| !line.is_empty())
			.map(|line| {
				let fields = line.split('#').collect::<Vec<_>>();
				let range_seconds = if fields.len() >= 4 {
					fields[2]
						.parse::<f32>()
						.ok()
						.zip(fields[3].parse::<f32>().ok())
						.filter(|(start, end)| {
							start.is_finite() && end.is_finite() && (*start != 0.0 || *end != 0.0)
						})
				} else {
					None
				};
				Caption {
					text: fields[0].to_owned(),
					tagged: fields.get(1).copied().unwrap_or_default().to_owned(),
					range_seconds,
				}
			})
			.collect(),
	)
}

/// Decode the clips admitted by `split` from the pack member `member`
/// under `dir`, in the split file's ID order.
///
/// `count` bounds the admitted clip count from the front of the split
/// order; `None` admits the complete split. A split ID without a
/// `new_joint_vecs` or `new_joints` member is a contract violation, not a
/// skipped sample: the manifest pins the corpus.
///
/// # Errors
///
/// Returns I/O errors reading the archive, `data_loss` for malformed npy
/// members, UTF-8 failures, missing clip members, frame-count mismatches,
/// or absent `Mean.npy`/`Std.npy`/split members.
pub(crate) fn decode_zip(
	dir: &Path,
	member: &str,
	pack: &str,
	split: &str,
	feature_dim: usize,
	joint_count: usize,
	count: Option<usize>,
) -> Result<Corpus> {
	let archive = dir.join(member);
	let mut stats = BTreeMap::new();
	let mut split_ids: [Vec<String>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
	extract::walk_zip_file(
		&archive,
		|name| {
			matches!(
				classify(name, &SPLIT_STEMS),
				Member::Mean | Member::Std | Member::Split(_)
			)
		},
		|name, data| {
			match classify(name, &SPLIT_STEMS) {
				Member::Mean | Member::Std => read_stat(pack, &mut stats, name, data, feature_dim)?,
				Member::Split(index) => split_ids[index] = read_split_ids(data, pack, name)?,
				_ => {}
			}
			Ok(())
		},
	)?;
	let (mean, standard_deviation) = (stats.remove("Mean.npy"), stats.remove("Std.npy"));
	let (mean, standard_deviation) = match (mean, standard_deviation) {
		(Some(mean), Some(std)) => (mean, std),
		_ => {
			return Err(Error::data_loss(format!(
				"{pack} lacks the Mean.npy/Std.npy pair"
			)));
		}
	};
	let selected = SPLIT_STEMS
		.iter()
		.position(|stem| *stem == split)
		.ok_or_else(|| Error::invalid_argument(format!("{pack} has no split file '{split}.txt'")))?;
	if split_ids[selected].is_empty() {
		return Err(Error::data_loss(format!(
			"{pack} split '{split}' is empty or absent"
		)));
	}

	let mut order = Vec::with_capacity(split_ids[selected].len());
	let mut membership = BTreeMap::<String, [bool; 4]>::new();
	for (index, ids) in split_ids.iter().enumerate() {
		for id in ids {
			membership.entry(id.clone()).or_default()[index] = true;
		}
	}
	for id in &split_ids[selected] {
		if let Some(&stems) = membership.get(id) {
			order.push((id.clone(), stems));
		}
	}
	if let Some(bound) = count {
		order.truncate(bound);
	}
	if order.is_empty() {
		return Err(Error::data_loss(format!(
			"{pack} split '{split}' admits no clips"
		)));
	}
	let wanted = order
		.iter()
		.map(|(id, _)| id.clone())
		.collect::<std::collections::BTreeSet<_>>();

	struct Parts {
		features: Option<(usize, Vec<f32>)>,
		joints: Option<(usize, Vec<f32>)>,
		captions: Vec<Caption>,
	}
	let mut parts = BTreeMap::<String, Parts>::new();
	for (id, _) in &order {
		parts.insert(
			id.clone(),
			Parts {
				features: None,
				joints: None,
				captions: Vec::new(),
			},
		);
	}
	extract::walk_zip_file(
		&archive,
		|name| match classify(name, &SPLIT_STEMS) {
			Member::Vec(id) | Member::Joints(id) | Member::Texts(id) => wanted.contains(id),
			_ => false,
		},
		|name, data| {
			let (kind, id) = match classify(name, &SPLIT_STEMS) {
				Member::Vec(id) => (0_u8, id),
				Member::Joints(id) => (1_u8, id),
				Member::Texts(id) => (2_u8, id),
				_ => return Ok(()),
			};
			let Some(part) = parts.get_mut(id) else {
				return Ok(());
			};
			match kind {
				0 => {
					let (shape, values) = npy_f32(pack, name, data)?;
					if shape.len() != 2 || shape[1] != feature_dim {
						return Err(Error::data_loss(format!(
							"{pack} member '{name}' shape {shape:?} is not [T, {feature_dim}]"
						)));
					}
					part.features = Some((shape[0], values));
				}
				1 => {
					let (shape, values) = npy_f32(pack, name, data)?;
					if shape.len() != 3 || shape[1] != joint_count || shape[2] != 3 {
						return Err(Error::data_loss(format!(
							"{pack} member '{name}' shape {shape:?} is not [T, {joint_count}, 3]"
						)));
					}
					part.joints = Some((shape[0], values));
				}
				_ => part.captions = read_captions(pack, name, data)?,
			}
			Ok(())
		},
	)?;

	let mut clips = Vec::with_capacity(order.len());
	let mut total_frames = 0_usize;
	for (id, splits) in order {
		let part = parts.remove(&id).unwrap_or_else(|| Parts {
			features: None,
			joints: None,
			captions: Vec::new(),
		});
		let (vec_frames, features) = part.features.ok_or_else(|| {
			Error::data_loss(format!("{pack} clip '{id}' lacks a new_joint_vecs member"))
		})?;
		let (joint_frames, joints) = part
			.joints
			.ok_or_else(|| Error::data_loss(format!("{pack} clip '{id}' lacks a new_joints member")))?;
		if vec_frames != joint_frames {
			return Err(Error::data_loss(format!(
				"{pack} clip '{id}' carries {vec_frames} feature frames but {joint_frames} joint frames"
			)));
		}
		total_frames = total_frames
			.checked_add(vec_frames)
			.ok_or_else(|| Error::data_loss(format!("{pack} frame count overflows usize")))?;
		clips.push(Clip {
			id,
			frames: vec_frames,
			features,
			joints,
			captions: part.captions,
			splits,
		});
	}
	Ok(Corpus {
		clips,
		mean,
		standard_deviation,
		total_frames,
	})
}

/// Emit one pack-specific motion `Dataset` over the HumanML3D layout.
///
/// `$name` is the public loader type, `$config`/`$split` the generated
/// config and split enum, `$caption`/`$info` the public record types the
/// macro also emits, and `$pack`/`$member` the manifest and archive file
/// name. All admitted packs carry `Train`/`Val`/`Test`/`TrainVal` split
/// variants, `train`/`val`/`test`/`train_val` split files, and the
/// generated `FEATURE_DIM`/`JOINT_COUNT`/`SPLIT_NAMES` consts imported by
/// the invoking module.
macro_rules! loader {
	($name:ident, $config:ident, $split:ident, $caption:ident, $info:ident, $pack:ident, $member:literal) => {
		use oa::data::{Dataset, Sample};
		use oa::matrix::{self, Matrix};
		use oa::{Error, Result, Runtime};
		use serde::{Deserialize, Serialize};

		use crate::core::decode::{Decoded, MatrixData};
		use crate::core::pack::{self, FetchProgress};

		/// One caption and its optional partial-clip time range.
		#[derive(Clone, Debug, Deserialize, Serialize)]
		pub struct $caption {
			/// Natural-language caption text before the first `#`.
			pub text: String,
			/// `word/TAG` annotation between the first and second `#`.
			pub tagged: String,
			/// `(start, end)` seconds when the line carries a usable range.
			pub range_seconds: Option<(f32, f32)>,
		}

		/// Host metadata for one motion clip.
		#[derive(Clone, Debug, Deserialize, Serialize)]
		pub struct $info {
			/// Clip identifier shared by all three member directories.
			pub clip_id: String,
			/// Frame count of the clip's motion rows.
			pub frames: usize,
			/// Membership in `SPLIT_NAMES` column order.
			pub splits: [bool; 4],
			/// The clip's caption lines in upstream order.
			pub captions: Vec<$caption>,
		}

		/// Device-resident motion corpus implementing [`oa::data::Dataset`].
		///
		/// `motions()` is the flat `[T, F]` F32 feature matrix in upstream
		/// (unstandardized) values; `joints()` is the flat `[T, J * 3]`
		/// position matrix. `clip_lengths()` and the host offsets carve one
		/// `[L, *]` slice per clip. `split_masks()` records the upstream
		/// split files in `SPLIT_NAMES` order so downstream subsetting does
		/// not re-walk the archive. `mean()`/`standard_deviation()` carry
		/// the `[F]` statistics for the workload's normalization policy.
		pub struct $name {
			motions: Matrix,
			joints: Matrix,
			clip_lengths: Matrix,
			split_masks: Matrix,
			mean: Matrix,
			standard_deviation: Matrix,
			offsets: Vec<i64>,
			records: Vec<$info>,
		}

		impl $name {
			/// Fetch, verify, and decode the pack on the host.
			///
			/// # Errors
			///
			/// Returns pack fetch/verification errors, archive decode
			/// errors, malformed npy or caption members, missing clip
			/// members, and arithmetic overflow errors.
			pub fn decode(config: &$config) -> Result<Decoded> {
				Self::decode_with_progress(config, &mut |_| true)
			}

			/// [`decode`](Self::decode) with a fetch progress callback.
			///
			/// # Errors
			///
			/// Returns the errors of [`decode`](Self::decode), plus
			/// `Cancelled` when `progress` aborts the fetch.
			pub fn decode_with_progress(
				config: &$config,
				progress: &mut impl FnMut(FetchProgress) -> bool,
			) -> Result<Decoded> {
				let root = match &config.cache_dir {
					Some(dir) => dir.clone(),
					None => pack::data_root()?,
				};
				let dir = pack::ensure_pack_with_progress(&$pack, &root, progress)?;
				let split = match config.split {
					$split::Train => "train",
					$split::Val => "val",
					$split::Test => "test",
					$split::TrainVal => "train_val",
				};
				let corpus = super::humanml3d::decode_zip(
					&dir,
					$member,
					$pack.name,
					split,
					FEATURE_DIM,
					JOINT_COUNT,
					config.count,
				)?;
				Self::decoded(corpus)
			}

			fn decoded(corpus: super::humanml3d::Corpus) -> Result<Decoded> {
				let mut motions = Vec::with_capacity(corpus.total_frames * FEATURE_DIM);
				let mut joints = Vec::with_capacity(corpus.total_frames * JOINT_COUNT * 3);
				let mut clip_lengths = Vec::with_capacity(corpus.clips.len());
				let mut split_masks = Vec::with_capacity(corpus.clips.len() * SPLIT_NAMES.len());
				let mut records = Vec::with_capacity(corpus.clips.len());
				for clip in &corpus.clips {
					motions.extend_from_slice(&clip.features);
					joints.extend_from_slice(&clip.joints);
					clip_lengths.push(clip.frames as f32);
					split_masks.extend(clip.splits.map(|member| member as u8 as f32));
					records.push($info {
						clip_id: clip.id.clone(),
						frames: clip.frames,
						splits: clip.splits,
						captions: clip
							.captions
							.iter()
							.map(|caption| $caption {
								text: caption.text.clone(),
								tagged: caption.tagged.clone(),
								range_seconds: caption.range_seconds,
							})
							.collect(),
					});
				}
				let text = serde_json::to_string(&records).map_err(|error| {
					Error::internal(format!("encode {} clip metadata: {error}", $pack.name))
				})?;
				Ok(Decoded {
					matrices: vec![
						MatrixData {
							name: "motions",
							shape: vec![corpus.total_frames, FEATURE_DIM],
							values: motions,
						},
						MatrixData {
							name: "joints",
							shape: vec![corpus.total_frames, JOINT_COUNT * 3],
							values: joints,
						},
						MatrixData {
							name: "clip_lengths",
							shape: vec![records.len()],
							values: clip_lengths,
						},
						MatrixData {
							name: "split_masks",
							shape: vec![records.len(), SPLIT_NAMES.len()],
							values: split_masks,
						},
						MatrixData {
							name: "mean",
							shape: vec![FEATURE_DIM],
							values: corpus.mean,
						},
						MatrixData {
							name: "std",
							shape: vec![FEATURE_DIM],
							values: corpus.standard_deviation,
						},
					],
					text: Some(text),
					seq_len: 0,
				})
			}

			/// [`load_on`](Self::load_on) with a fetch progress callback.
			///
			/// # Errors
			///
			/// Returns the errors of [`load_on`](Self::load_on), plus
			/// `Cancelled` when `progress` aborts the fetch.
			pub fn load_with_progress_on(
				engine: &Runtime,
				config: &$config,
				progress: &mut impl FnMut(FetchProgress) -> bool,
			) -> Result<Self> {
				let decoded = Self::decode_with_progress(config, progress)?;
				let lengths = &decoded.matrix("clip_lengths")?.values;
				let mut offsets = Vec::with_capacity(lengths.len() + 1);
				offsets.push(0_i64);
				for length in lengths {
					if length.fract() != 0.0 || *length < 0.0 || *length > i64::MAX as f32 {
						return Err(Error::data_loss(format!(
							"{} clip length is not a nonnegative integer",
							$pack.name
						)));
					}
					let next = offsets
						.last()
						.and_then(|offset| offset.checked_add(*length as i64))
						.ok_or_else(|| Error::data_loss(format!("{} frame offsets overflow", $pack.name)))?;
					offsets.push(next);
				}
				let text = decoded
					.text
					.as_deref()
					.ok_or_else(|| Error::data_loss(format!("{} decode lacks clip metadata", $pack.name)))?;
				let records: Vec<$info> = serde_json::from_str(text)
					.map_err(|error| Error::data_loss(format!("decode {} metadata: {error}", $pack.name)))?;
				if records.len() != lengths.len() {
					return Err(Error::data_loss(format!(
						"{} metadata count disagrees with clip lengths",
						$pack.name
					)));
				}
				Ok(Self {
					motions: decoded.upload("motions", engine)?,
					joints: decoded.upload("joints", engine)?,
					clip_lengths: decoded.upload("clip_lengths", engine)?,
					split_masks: decoded.upload("split_masks", engine)?,
					mean: decoded.upload("mean", engine)?,
					standard_deviation: decoded.upload("std", engine)?,
					offsets,
					records,
				})
			}

			/// Flat `[T, F]` F32 feature matrix, upstream unstandardized rows.
			#[must_use]
			pub const fn motions(&self) -> &Matrix {
				&self.motions
			}

			/// Flat `[T, J * 3]` F32 world-space joint position matrix.
			#[must_use]
			pub const fn joints(&self) -> &Matrix {
				&self.joints
			}

			/// `[N]` F32 frame count per clip.
			#[must_use]
			pub const fn clip_lengths(&self) -> &Matrix {
				&self.clip_lengths
			}

			/// `[N, 4]` F32 0/1 split membership in `SPLIT_NAMES` column order.
			#[must_use]
			pub const fn split_masks(&self) -> &Matrix {
				&self.split_masks
			}

			/// `[F]` F32 `Mean.npy` feature row.
			#[must_use]
			pub const fn mean(&self) -> &Matrix {
				&self.mean
			}

			/// `[F]` F32 `Std.npy` feature row.
			#[must_use]
			pub const fn standard_deviation(&self) -> &Matrix {
				&self.standard_deviation
			}

			/// Exact host metadata in dataset order.
			#[must_use]
			pub fn records(&self) -> &[$info] {
				&self.records
			}

			/// Number of admitted clips.
			#[must_use]
			pub fn count(&self) -> usize {
				self.records.len()
			}

			/// Return one `[L, F]` F32 feature slice on the owning engine.
			///
			/// # Errors
			///
			/// Returns `out_of_range` when `index` is outside the dataset,
			/// or the matrix slice error for the selected rows.
			pub fn motion(&self, index: i64) -> Result<Matrix> {
				self.rows(&self.motions, index)
			}

			/// Return one `[L, J * 3]` F32 joint position slice.
			///
			/// # Errors
			///
			/// Returns `out_of_range` when `index` is outside the dataset,
			/// or the matrix slice error for the selected rows.
			pub fn joint_positions(&self, index: i64) -> Result<Matrix> {
				self.rows(&self.joints, index)
			}

			/// Host-side captions for clip `index`.
			///
			/// # Errors
			///
			/// Returns `out_of_range` when `index` is outside the dataset.
			pub fn captions(&self, index: i64) -> Result<&[$caption]> {
				let index = self.index(index)?;
				Ok(&self.records[index].captions)
			}

			fn rows(&self, matrix: &Matrix, index: i64) -> Result<Matrix> {
				let index = self.index(index)?;
				matrix::slice(matrix, 0, self.offsets[index], self.offsets[index + 1])
			}

			fn index(&self, index: i64) -> Result<usize> {
				if index < 0 || index >= self.records.len() as i64 {
					return Err(Error::out_of_range(format!(
						"{} index is outside the dataset",
						$pack.name
					)));
				}
				Ok(index as usize)
			}
		}

		impl Dataset for $name {
			fn len(&self) -> i64 {
				i64::try_from(self.records.len()).unwrap_or(i64::MAX)
			}

			fn get_item(&self, index: i64) -> Result<Matrix> {
				self.motion(index)
			}

			fn get_sample(&self, index: i64) -> Result<Sample> {
				let x = self.get_item(index)?;
				let y = self.joint_positions(index)?;
				Ok(Sample::new_with_label(x, y))
			}
		}
	};
}

pub(crate) use loader;
