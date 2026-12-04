//! Robomimic Lift PH low-dim as a variable-length trajectory
//! [`oa::data::Dataset`].
//!
//! `low_dim.hdf5` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `robomimic_ph_lift_low_dim/1.0.1`. Its 200 `/data/demo_*` groups decode
//! to flat `[T, *]` F32 step matrices. `get_item` returns one `[L, 55]`
//! flattened-observation slice; `get_sample` pairs it with the matching
//! `[L, 7]` action slice. Exact episode IDs, source lengths, and mask
//! membership remain in [`RobomimicEpisodeInfo`].

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};
use serde::{Deserialize, Serialize};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::h5::{self, Element};
use crate::core::pack::{self, FetchProgress};

#[path = "robomimic_ph_lift_low_dim.gen.rs"]
mod generated;

pub(crate) use generated::ROBOMIMIC_PH_LIFT_LOW_DIM_PACK;
pub use generated::{
	ACTION_WIDTH, CONFIG_HORIZON, EPISODE_COUNT, MASK_NAMES, OBSERVATION_FIELDS, OBSERVATION_WIDTH,
	OBSERVATION_WIDTHS, RobomimicPhLiftLowDimConfig, STATE_WIDTH,
};

/// Host metadata for one robomimic Lift PH episode.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RobomimicEpisodeInfo {
	/// TFDS episode ID, equal to the source HDF5 group name.
	pub episode_id: String,
	/// Numeric `demo_*` suffix.
	pub demo: u32,
	/// Decoded RLDS step count, including the appended terminal step.
	pub steps: usize,
	/// Source HDF5 transition count before TFDS appends the terminal step.
	pub source_steps: usize,
	/// TFDS-configured maximum horizon for this config.
	pub horizon: usize,
	/// Mask membership in [`MASK_NAMES`] column order.
	pub masks: [bool; 8],
}

/// Device-resident robomimic Lift PH low-dim dataset implementing
/// [`oa::data::Dataset`].
///
/// `observations()` flattens the 11 TFDS low-dim observation tensors into
/// `[T, 55]` columns in [`OBSERVATION_FIELDS`] order. `actions()` is
/// `[T, 7]`, `rewards()` and `discounts()` are `[T]`, `flags()` is `[T, 3]`
/// in `(is_first, is_last, is_terminal)` order, and `states()` is `[T, 32]`.
/// `step_lengths()` and the host offsets carve one `[L, *]` episode slice.
pub struct RobomimicPhLiftLowDim {
	observations: Matrix,
	actions: Matrix,
	rewards: Matrix,
	discounts: Matrix,
	flags: Matrix,
	states: Matrix,
	step_lengths: Matrix,
	horizons: Matrix,
	episodes: Matrix,
	masks: Matrix,
	offsets: Vec<i64>,
	records: Vec<RobomimicEpisodeInfo>,
}

impl RobomimicPhLiftLowDim {
	/// Fetch, verify, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, HDF5 structure errors, schema
	/// mismatches, malformed episode names, and numeric conversion errors.
	pub fn decode(config: &RobomimicPhLiftLowDimConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled` when
	/// `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &RobomimicPhLiftLowDimConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&ROBOMIMIC_PH_LIFT_LOW_DIM_PACK, &root, progress)?;
		let file = dir.join("low_dim.hdf5");
		let names = h5::group_names(&file, "data")?;
		if names.len() != EPISODE_COUNT {
			return Err(Error::data_loss(format!(
				"robomimic_ph_lift_low_dim carries {} episodes, expected {EPISODE_COUNT}",
				names.len()
			)));
		}
		let masks = read_masks(&file, &names)?;

		let mut observations = Vec::new();
		let mut actions = Vec::new();
		let mut rewards = Vec::new();
		let mut discounts = Vec::new();
		let mut flags = Vec::new();
		let mut states = Vec::new();
		let mut step_lengths = Vec::with_capacity(names.len());
		let mut horizons = Vec::with_capacity(names.len());
		let mut episodes = Vec::with_capacity(names.len());
		let mut mask_values = Vec::with_capacity(names.len() * MASK_NAMES.len());
		let mut records = Vec::with_capacity(names.len());

		for (index, name) in names.iter().enumerate() {
			let prefix = format!("data/{name}");
			let demo = parse_demo(name)?;
			let source_actions = read_matrix(&file, &format!("{prefix}/actions"), ACTION_WIDTH)?;
			let source_steps = source_actions.len() / ACTION_WIDTH;
			let dones = read_i64_vector(&file, &format!("{prefix}/dones"), source_steps)?;
			let source_rewards = read_vector(&file, &format!("{prefix}/rewards"), source_steps)?;
			let source_states = read_matrix(&file, &format!("{prefix}/states"), STATE_WIDTH)?;
			if source_states.len() / STATE_WIDTH != source_steps {
				return Err(Error::data_loss(format!(
					"robomimic_ph_lift_low_dim episode {name} states length disagrees with actions"
				)));
			}

			let mut observation_fields = Vec::with_capacity(OBSERVATION_FIELDS.len());
			for (field_index, field) in OBSERVATION_FIELDS.iter().enumerate() {
				let width = OBSERVATION_WIDTHS[field_index];
				let current = read_matrix(&file, &format!("{prefix}/obs/{field}"), width)?;
				let next = read_matrix(&file, &format!("{prefix}/next_obs/{field}"), width)?;
				if current.len() / width != source_steps || next.len() / width != source_steps {
					return Err(Error::data_loss(format!(
						"robomimic_ph_lift_low_dim episode {name} observation {field} length disagrees with actions"
					)));
				}
				let mut rows = current;
				rows.extend_from_slice(last_row(&next, width, name, field)?);
				observation_fields.push(rows);
			}
			observations.reserve((source_steps + 1) * OBSERVATION_WIDTH);
			for step in 0..=source_steps {
				for (field_index, width) in OBSERVATION_WIDTHS.iter().enumerate() {
					let at = step * width;
					observations.extend_from_slice(&observation_fields[field_index][at..at + width]);
				}
			}

			actions.extend_from_slice(&source_actions);
			actions.resize(actions.len() + ACTION_WIDTH, 0.0);
			rewards.extend_from_slice(&source_rewards);
			rewards.push(0.0);
			discounts.extend(std::iter::repeat_n(1.0, source_steps));
			discounts.push(0.0);
			for (step, done) in dones.iter().copied().chain(std::iter::once(0)).enumerate() {
				flags.push((step == 0) as u8 as f32);
				flags.push((step == source_steps) as u8 as f32);
				flags.push(done as f32);
			}
			states.extend_from_slice(&source_states);
			states.resize(states.len() + STATE_WIDTH, 0.0);

			let steps = source_steps + 1;
			step_lengths.push(steps as f32);
			horizons.push(CONFIG_HORIZON as f32);
			episodes.push(demo as f32);
			mask_values.extend(masks[index].map(|value| value as u8 as f32));
			records.push(RobomimicEpisodeInfo {
				episode_id: name.clone(),
				demo,
				steps,
				source_steps,
				horizon: CONFIG_HORIZON,
				masks: masks[index],
			});
		}

		let step_count = records
			.iter()
			.try_fold(0_usize, |count, record| count.checked_add(record.steps))
			.ok_or_else(|| Error::data_loss("robomimic_ph_lift_low_dim step count overflows usize"))?;
		let text = serde_json::to_string(&records).map_err(|error| {
			Error::internal(format!(
				"encode robomimic_ph_lift_low_dim metadata: {error}"
			))
		})?;
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "observations",
					shape: vec![step_count, OBSERVATION_WIDTH],
					values: observations,
				},
				MatrixData {
					name: "actions",
					shape: vec![step_count, ACTION_WIDTH],
					values: actions,
				},
				MatrixData {
					name: "rewards",
					shape: vec![step_count],
					values: rewards,
				},
				MatrixData {
					name: "discounts",
					shape: vec![step_count],
					values: discounts,
				},
				MatrixData {
					name: "flags",
					shape: vec![step_count, 3],
					values: flags,
				},
				MatrixData {
					name: "states",
					shape: vec![step_count, STATE_WIDTH],
					values: states,
				},
				MatrixData {
					name: "step_lengths",
					shape: vec![records.len()],
					values: step_lengths,
				},
				MatrixData {
					name: "horizons",
					shape: vec![records.len()],
					values: horizons,
				},
				MatrixData {
					name: "episodes",
					shape: vec![records.len()],
					values: episodes,
				},
				MatrixData {
					name: "masks",
					shape: vec![records.len(), MASK_NAMES.len()],
					values: mask_values,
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
	/// Returns the errors of [`load_on`](Self::load_on), plus `Cancelled` when
	/// the callback aborts a fetch.
	pub fn load_with_progress_on(
		engine: &Runtime,
		config: &RobomimicPhLiftLowDimConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		let lengths = &decoded.matrix("step_lengths")?.values;
		let mut offsets = Vec::with_capacity(lengths.len() + 1);
		offsets.push(0_i64);
		for length in lengths {
			if length.fract() != 0.0 || *length < 0.0 || *length > i64::MAX as f32 {
				return Err(Error::data_loss(
					"robomimic_ph_lift_low_dim step length is not a nonnegative integer",
				));
			}
			let next = offsets
				.last()
				.and_then(|offset| offset.checked_add(*length as i64))
				.ok_or_else(|| Error::data_loss("robomimic_ph_lift_low_dim step offsets overflow"))?;
			offsets.push(next);
		}
		let text = decoded
			.text
			.as_deref()
			.ok_or_else(|| Error::data_loss("robomimic_ph_lift_low_dim decode lacks episode metadata"))?;
		let records: Vec<RobomimicEpisodeInfo> = serde_json::from_str(text).map_err(|error| {
			Error::data_loss(format!(
				"decode robomimic_ph_lift_low_dim metadata: {error}"
			))
		})?;
		if records.len() != lengths.len() {
			return Err(Error::data_loss(
				"robomimic_ph_lift_low_dim metadata count disagrees with step lengths",
			));
		}
		Ok(Self {
			observations: decoded.upload("observations", engine)?,
			actions: decoded.upload("actions", engine)?,
			rewards: decoded.upload("rewards", engine)?,
			discounts: decoded.upload("discounts", engine)?,
			flags: decoded.upload("flags", engine)?,
			states: decoded.upload("states", engine)?,
			step_lengths: decoded.upload("step_lengths", engine)?,
			horizons: decoded.upload("horizons", engine)?,
			episodes: decoded.upload("episodes", engine)?,
			masks: decoded.upload("masks", engine)?,
			offsets,
			records,
		})
	}

	/// Flat `[T, 55]` F32 observation matrix in [`OBSERVATION_FIELDS`] order.
	#[must_use]
	pub const fn observations(&self) -> &Matrix {
		&self.observations
	}

	/// Flat `[T, 7]` F32 action matrix.
	#[must_use]
	pub const fn actions(&self) -> &Matrix {
		&self.actions
	}

	/// `[T]` F32 reward matrix; TFDS appends zero to each episode.
	#[must_use]
	pub const fn rewards(&self) -> &Matrix {
		&self.rewards
	}

	/// `[T]` F32 discount matrix; TFDS appends zero to each episode.
	#[must_use]
	pub const fn discounts(&self) -> &Matrix {
		&self.discounts
	}

	/// `[T, 3]` F32 flags in `(is_first, is_last, is_terminal)` order.
	#[must_use]
	pub const fn flags(&self) -> &Matrix {
		&self.flags
	}

	/// Flat `[T, 32]` F32 simulator state matrix.
	#[must_use]
	pub const fn states(&self) -> &Matrix {
		&self.states
	}

	/// `[N]` F32 decoded step count per episode.
	#[must_use]
	pub const fn step_lengths(&self) -> &Matrix {
		&self.step_lengths
	}

	/// `[N]` F32 configured maximum horizon per episode.
	#[must_use]
	pub const fn horizons(&self) -> &Matrix {
		&self.horizons
	}

	/// `[N]` F32 numeric `demo_*` suffix per episode.
	#[must_use]
	pub const fn episodes(&self) -> &Matrix {
		&self.episodes
	}

	/// `[N, 8]` F32 mask matrix in [`MASK_NAMES`] column order.
	#[must_use]
	pub const fn masks(&self) -> &Matrix {
		&self.masks
	}

	/// Exact host metadata in dataset order.
	#[must_use]
	pub fn records(&self) -> &[RobomimicEpisodeInfo] {
		&self.records
	}

	/// Number of decoded episodes.
	#[must_use]
	pub fn count(&self) -> usize {
		self.records.len()
	}

	/// Return one `[L, 55]` F32 observation slice on the owning engine.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside the dataset, or the
	/// matrix slice error for the selected rows.
	pub fn observation(&self, index: i64) -> Result<Matrix> {
		self.rows(&self.observations, index)
	}

	/// Return one `[L, width]` field slice from the flattened observation
	/// matrix.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an invalid episode or field index, or a
	/// matrix slice error.
	pub fn observation_field(&self, index: i64, field: usize) -> Result<Matrix> {
		if field >= OBSERVATION_FIELDS.len() {
			return Err(Error::out_of_range(
				"robomimic_ph_lift_low_dim observation field is outside the schema",
			));
		}
		let start = OBSERVATION_WIDTHS[..field].iter().sum::<usize>() as i64;
		let end = start + OBSERVATION_WIDTHS[field] as i64;
		let episode = self.observation(index)?;
		matrix::slice(&episode, 1, start, end)
	}

	/// Return one `[L, 7]` F32 action slice.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an invalid episode or a matrix slice error.
	pub fn action(&self, index: i64) -> Result<Matrix> {
		self.rows(&self.actions, index)
	}

	/// Return one `[L, 32]` F32 simulator state slice.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an invalid episode or a matrix slice error.
	pub fn state(&self, index: i64) -> Result<Matrix> {
		self.rows(&self.states, index)
	}

	/// Return one `[L, 3]` F32 flag slice.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an invalid episode or a matrix slice error.
	pub fn flag(&self, index: i64) -> Result<Matrix> {
		self.rows(&self.flags, index)
	}

	/// Return one `[L]` F32 reward slice.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an invalid episode or a matrix slice error.
	pub fn reward(&self, index: i64) -> Result<Matrix> {
		self.rows(&self.rewards, index)
	}

	/// Return one `[L]` F32 discount slice.
	///
	/// # Errors
	///
	/// Returns `out_of_range` for an invalid episode or a matrix slice error.
	pub fn discount(&self, index: i64) -> Result<Matrix> {
		self.rows(&self.discounts, index)
	}

	fn rows(&self, matrix: &Matrix, index: i64) -> Result<Matrix> {
		let index = self.index(index)?;
		matrix::slice(matrix, 0, self.offsets[index], self.offsets[index + 1])
	}

	fn index(&self, index: i64) -> Result<usize> {
		if index < 0 || index >= self.records.len() as i64 {
			return Err(Error::out_of_range(
				"robomimic_ph_lift_low_dim index is outside the dataset",
			));
		}
		Ok(index as usize)
	}
}

impl Dataset for RobomimicPhLiftLowDim {
	fn len(&self) -> i64 {
		i64::try_from(self.records.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.observation(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.get_item(index)?;
		let y = self.action(index)?;
		Ok(Sample::new_with_label(x, y))
	}
}

fn parse_demo(name: &str) -> Result<u32> {
	name
		.strip_prefix("demo_")
		.and_then(|text| text.parse::<u32>().ok())
		.ok_or_else(|| {
			Error::data_loss(format!(
				"robomimic_ph_lift_low_dim episode group '{name}' is not demo_<n>"
			))
		})
}

fn read_masks(file: &std::path::Path, names: &[String]) -> Result<Vec<[bool; 8]>> {
	let mut masks = vec![[false; 8]; names.len()];
	for (column, mask_name) in MASK_NAMES.iter().enumerate() {
		let dataset = h5::open_dataset(file, &format!("mask/{mask_name}"))?;
		if dataset.element != Element::String || dataset.element_size == 0 {
			return Err(Error::data_loss(format!(
				"robomimic_ph_lift_low_dim mask {mask_name} is not a fixed string dataset"
			)));
		}
		let bytes = h5::read_dataset_rows(file, &dataset, u64::MAX)?;
		for chunk in bytes.chunks_exact(dataset.element_size as usize) {
			let end = chunk
				.iter()
				.position(|&byte| byte == 0)
				.unwrap_or(chunk.len());
			let name = std::str::from_utf8(&chunk[..end]).map_err(|_| {
				Error::data_loss(format!(
					"robomimic_ph_lift_low_dim mask {mask_name} carries non-UTF-8 episode ID"
				))
			})?;
			let Some(index) = names.iter().position(|episode| episode == name) else {
				return Err(Error::data_loss(format!(
					"robomimic_ph_lift_low_dim mask {mask_name} references unknown episode {name}"
				)));
			};
			masks[index][column] = true;
		}
		if bytes.len() % dataset.element_size as usize != 0 {
			return Err(Error::data_loss(format!(
				"robomimic_ph_lift_low_dim mask {mask_name} has truncated string elements"
			)));
		}
	}
	Ok(masks)
}

fn read_matrix(file: &std::path::Path, path: &str, width: usize) -> Result<Vec<f32>> {
	let dataset = h5::open_dataset(file, path)?;
	if dataset.element != Element::Float
		|| dataset.element_size != 8
		|| dataset.shape.len() != 2
		|| dataset.shape[1] != width as u64
	{
		return Err(Error::data_loss(format!(
			"robomimic_ph_lift_low_dim dataset {path} is not [N, {width}] float64"
		)));
	}
	let bytes = h5::read_dataset_rows(file, &dataset, u64::MAX)?;
	f64_values(&bytes, path)
}

fn read_vector(file: &std::path::Path, path: &str, rows: usize) -> Result<Vec<f32>> {
	let dataset = h5::open_dataset(file, path)?;
	if dataset.element != Element::Float
		|| dataset.element_size != 8
		|| dataset.shape != [rows as u64]
	{
		return Err(Error::data_loss(format!(
			"robomimic_ph_lift_low_dim dataset {path} is not [{rows}] float64"
		)));
	}
	let bytes = h5::read_dataset_rows(file, &dataset, u64::MAX)?;
	f64_values(&bytes, path)
}

fn read_i64_vector(file: &std::path::Path, path: &str, rows: usize) -> Result<Vec<i64>> {
	let dataset = h5::open_dataset(file, path)?;
	if dataset.element != Element::Signed
		|| dataset.element_size != 8
		|| dataset.shape != [rows as u64]
	{
		return Err(Error::data_loss(format!(
			"robomimic_ph_lift_low_dim dataset {path} is not [{rows}] int64"
		)));
	}
	let bytes = h5::read_dataset_rows(file, &dataset, u64::MAX)?;
	let (chunks, remainder) = bytes.as_chunks::<8>();
	if !remainder.is_empty() {
		return Err(Error::data_loss(format!(
			"robomimic_ph_lift_low_dim dataset {path} has truncated int64 elements"
		)));
	}
	Ok(
		chunks
			.iter()
			.map(|chunk| i64::from_le_bytes(*chunk))
			.collect(),
	)
}

fn f64_values(bytes: &[u8], path: &str) -> Result<Vec<f32>> {
	let (chunks, remainder) = bytes.as_chunks::<8>();
	if !remainder.is_empty() {
		return Err(Error::data_loss(format!(
			"robomimic_ph_lift_low_dim dataset {path} has truncated float64 elements"
		)));
	}
	Ok(
		chunks
			.iter()
			.map(|chunk| f64::from_le_bytes(*chunk) as f32)
			.collect(),
	)
}

fn last_row<'a>(values: &'a [f32], width: usize, episode: &str, field: &str) -> Result<&'a [f32]> {
	values
		.get(values.len().saturating_sub(width)..)
		.filter(|row| row.len() == width)
		.ok_or_else(|| {
			Error::data_loss(format!(
				"robomimic_ph_lift_low_dim episode {episode} observation {field} is empty"
			))
		})
}
