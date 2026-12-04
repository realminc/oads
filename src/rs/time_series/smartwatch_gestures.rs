//! SmartWatch Gestures as a variable-length time-series
//! [`oa::data::Dataset`].
//!
//! `gestures-dataset.zip` is materialized through
//! [`ensure_pack`](crate::core::pack::ensure_pack) under
//! `smartwatch_gestures/1.0.0`. The 3,251 sequence files decode to one flat
//! `[T, 6]` F32 event matrix plus `[N]` lengths, gesture labels,
//! participants, and attempts. Each event row carries elapsed milliseconds
//! for the three source clocks followed by accelerometer `x`, `y`, and `z`.
//! Elapsed clocks keep the device representation meaningful: the source's
//! absolute millisecond/nanosecond clocks exceed exact F32 integer range.
//! The exact absolute start timestamps remain available in
//! [`SmartwatchGestureInfo`]; subtracting them is otherwise lossless at the
//! precision represented by F32.
//!
//! `get_item` returns one variable-length `[L, 6]` device slice. Variable
//! lengths do not collate into a dense batch; callers choose a padding,
//! truncation, or windowing policy.

use oa::data::{Dataset, Sample};
use oa::matrix::{self, Matrix};
use oa::{Error, Result, Runtime};
use serde::{Deserialize, Serialize};

use crate::core::decode::{Decoded, MatrixData};
use crate::core::extract;
use crate::core::pack::{self, FetchProgress};

#[path = "smartwatch_gestures.gen.rs"]
mod generated;

pub(crate) use generated::SMARTWATCH_GESTURES_PACK;
pub use generated::{GESTURES, SEQUENCE_COUNT, SERIES_WIDTH, SmartwatchGesturesConfig};

const NANOS_PER_MILLISECOND: f64 = 1_000_000.0;
const EXACT_F32_INTEGER: u64 = 1 << 24;

/// Host metadata for one SmartWatch Gestures sequence.
///
/// Timestamp fields are the exact first-row values from the source member.
/// `time_millis` is Android `System.currentTimeMillis()`, `time_nanos` is
/// `System.nanoTime()`, and `time_event` is the sensor event timestamp; the
/// latter two source columns are nanoseconds. Device event rows use elapsed
/// milliseconds relative to these starts because dense OA matrices are F32.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SmartwatchGestureInfo {
	/// TFDS example key: `participant * 10000 + gesture_dir * 100 + attempt`.
	pub key: u32,
	/// Zip member path carrying this sequence.
	pub path: String,
	/// One-based source participant number.
	pub participant: u8,
	/// One-based repetition number within the participant/gesture directory.
	pub attempt: u8,
	/// Zero-based gesture index into [`GESTURES`].
	pub gesture: u8,
	/// Number of event rows in the sequence.
	pub length: usize,
	/// Exact first-row `System.currentTimeMillis()` value.
	pub start_time_millis: u64,
	/// Exact first-row `System.nanoTime()` value in nanoseconds.
	pub start_time_nanos: u64,
	/// Exact first-row sensor event timestamp in nanoseconds.
	pub start_time_event: u64,
}

#[derive(Debug)]
struct RawRow {
	time_millis: u64,
	time_nanos: u64,
	time_event: u64,
	acceleration: [f32; 3],
}

#[derive(Debug)]
struct RawSequence {
	info: SmartwatchGestureInfo,
	rows: Vec<RawRow>,
}

/// Device-resident SmartWatch Gestures dataset implementing
/// [`oa::data::Dataset`].
///
/// `events()` is the flat `[T, 6]` F32 matrix. Columns are elapsed
/// `time_millis` milliseconds, elapsed `time_nanos` milliseconds, elapsed
/// `time_event` milliseconds, then accelerometer `x`, `y`, and `z`. Clocks
/// are relative to the first row of their owning sequence. `event_lengths()`
/// and the host offsets carve one variable-length `[L, 6]` sequence per
/// sample; `gestures()` is the `[N]` F32 zero-based label matrix.
pub struct SmartwatchGestures {
	events: Matrix,
	event_lengths: Matrix,
	gestures: Matrix,
	participants: Matrix,
	attempts: Matrix,
	offsets: Vec<i64>,
	records: Vec<SmartwatchGestureInfo>,
}

impl SmartwatchGestures {
	/// Fetch, verify, and decode the pack on the host.
	///
	/// # Errors
	///
	/// Returns pack fetch/verification errors, zip member errors, malformed
	/// path or row errors, timestamp ordering errors, and numeric conversion
	/// errors.
	pub fn decode(config: &SmartwatchGesturesConfig) -> Result<Decoded> {
		Self::decode_with_progress(config, &mut |_| true)
	}

	/// [`decode`](Self::decode) with a fetch progress callback.
	///
	/// # Errors
	///
	/// Returns the errors of [`decode`](Self::decode), plus `Cancelled` when
	/// `progress` aborts the fetch.
	pub fn decode_with_progress(
		config: &SmartwatchGesturesConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Decoded> {
		let root = match &config.cache_dir {
			Some(dir) => dir.clone(),
			None => pack::data_root()?,
		};
		let dir = pack::ensure_pack_with_progress(&SMARTWATCH_GESTURES_PACK, &root, progress)?;
		let mut sequences = Vec::new();
		extract::walk_zip_file(
			&dir.join("gestures-dataset.zip"),
			is_sequence_member,
			|name, data| {
				sequences.push(parse_sequence(name, data)?);
				Ok(())
			},
		)?;
		sequences.sort_by(|left, right| left.info.path.cmp(&right.info.path));
		if sequences.len() != SEQUENCE_COUNT {
			return Err(Error::data_loss(format!(
				"smartwatch_gestures decode produced {} sequences, expected {SEQUENCE_COUNT}",
				sequences.len()
			)));
		}

		let row_count = sequences.iter().try_fold(0_usize, |count, sequence| {
			count
				.checked_add(sequence.rows.len())
				.ok_or_else(|| Error::data_loss("smartwatch_gestures row count overflows usize"))
		})?;
		let mut events = Vec::with_capacity(
			row_count
				.checked_mul(SERIES_WIDTH)
				.ok_or_else(|| Error::data_loss("smartwatch_gestures event count overflows usize"))?,
		);
		let mut event_lengths = Vec::with_capacity(sequences.len());
		let mut gestures = Vec::with_capacity(sequences.len());
		let mut participants = Vec::with_capacity(sequences.len());
		let mut attempts = Vec::with_capacity(sequences.len());
		for sequence in &sequences {
			let first = sequence
				.rows
				.first()
				.ok_or_else(|| Error::data_loss("smartwatch_gestures sequence is empty"))?;
			event_lengths.push(sequence.rows.len() as f32);
			gestures.push(f32::from(sequence.info.gesture));
			participants.push(f32::from(sequence.info.participant));
			attempts.push(f32::from(sequence.info.attempt));
			for row in &sequence.rows {
				events.push(elapsed_millis(
					first.time_millis,
					row.time_millis,
					&sequence.info.path,
					"time_millis",
				)?);
				events.push(elapsed_nanos_as_millis(
					first.time_nanos,
					row.time_nanos,
					&sequence.info.path,
					"time_nanos",
				)?);
				events.push(elapsed_nanos_as_millis(
					first.time_event,
					row.time_event,
					&sequence.info.path,
					"time_event",
				)?);
				events.extend(row.acceleration);
			}
		}
		let records = sequences
			.iter()
			.map(|sequence| sequence.info.clone())
			.collect::<Vec<_>>();
		let text = serde_json::to_string(&records)
			.map_err(|error| Error::internal(format!("encode smartwatch_gestures metadata: {error}")))?;
		Ok(Decoded {
			matrices: vec![
				MatrixData {
					name: "events",
					shape: vec![row_count, SERIES_WIDTH],
					values: events,
				},
				MatrixData {
					name: "event_lengths",
					shape: vec![sequences.len()],
					values: event_lengths,
				},
				MatrixData {
					name: "gestures",
					shape: vec![sequences.len()],
					values: gestures,
				},
				MatrixData {
					name: "participants",
					shape: vec![sequences.len()],
					values: participants,
				},
				MatrixData {
					name: "attempts",
					shape: vec![sequences.len()],
					values: attempts,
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
		config: &SmartwatchGesturesConfig,
		progress: &mut impl FnMut(FetchProgress) -> bool,
	) -> Result<Self> {
		let decoded = Self::decode_with_progress(config, progress)?;
		let lengths = &decoded.matrix("event_lengths")?.values;
		let mut offsets = Vec::with_capacity(lengths.len() + 1);
		offsets.push(0_i64);
		for length in lengths {
			if length.fract() != 0.0 || *length < 0.0 || *length > i64::MAX as f32 {
				return Err(Error::data_loss(
					"smartwatch_gestures event length is not a nonnegative integer",
				));
			}
			let next = offsets
				.last()
				.and_then(|offset| offset.checked_add(*length as i64))
				.ok_or_else(|| Error::data_loss("smartwatch_gestures event offsets overflow"))?;
			offsets.push(next);
		}
		let text = decoded
			.text
			.as_deref()
			.ok_or_else(|| Error::data_loss("smartwatch_gestures decode lacks sequence metadata"))?;
		let records: Vec<SmartwatchGestureInfo> = serde_json::from_str(text)
			.map_err(|error| Error::data_loss(format!("decode smartwatch_gestures metadata: {error}")))?;
		if records.len() != lengths.len() {
			return Err(Error::data_loss(
				"smartwatch_gestures metadata count disagrees with event lengths",
			));
		}
		Ok(Self {
			events: decoded.upload("events", engine)?,
			event_lengths: decoded.upload("event_lengths", engine)?,
			gestures: decoded.upload("gestures", engine)?,
			participants: decoded.upload("participants", engine)?,
			attempts: decoded.upload("attempts", engine)?,
			offsets,
			records,
		})
	}

	/// Flat `[T, 6]` F32 elapsed-clock/acceleration event matrix.
	#[must_use]
	pub const fn events(&self) -> &Matrix {
		&self.events
	}

	/// `[N]` F32 row count per sequence.
	#[must_use]
	pub const fn event_lengths(&self) -> &Matrix {
		&self.event_lengths
	}

	/// `[N]` F32 zero-based gesture indices into [`GESTURES`].
	#[must_use]
	pub const fn gestures(&self) -> &Matrix {
		&self.gestures
	}

	/// `[N]` F32 one-based participant numbers.
	#[must_use]
	pub const fn participants(&self) -> &Matrix {
		&self.participants
	}

	/// `[N]` F32 one-based attempt numbers.
	#[must_use]
	pub const fn attempts(&self) -> &Matrix {
		&self.attempts
	}

	/// Exact host metadata in dataset order.
	#[must_use]
	pub fn records(&self) -> &[SmartwatchGestureInfo] {
		&self.records
	}

	/// Number of variable-length sequences.
	#[must_use]
	pub fn count(&self) -> usize {
		self.records.len()
	}

	/// Return one `[L, 6]` F32 sequence slice on the owning engine.
	///
	/// # Errors
	///
	/// Returns `out_of_range` when `index` is outside the dataset, or the
	/// matrix slice error for the selected rows.
	pub fn sequence(&self, index: i64) -> Result<Matrix> {
		let index = self.index(index)?;
		matrix::slice(
			&self.events,
			0,
			self.offsets[index],
			self.offsets[index + 1],
		)
	}

	fn index(&self, index: i64) -> Result<usize> {
		if index < 0 || index >= self.records.len() as i64 {
			return Err(Error::out_of_range(
				"smartwatch_gestures index is outside the dataset",
			));
		}
		Ok(index as usize)
	}
}

impl Dataset for SmartwatchGestures {
	fn len(&self) -> i64 {
		i64::try_from(self.records.len()).unwrap_or(i64::MAX)
	}

	fn get_item(&self, index: i64) -> Result<Matrix> {
		self.sequence(index)
	}

	fn get_sample(&self, index: i64) -> Result<Sample> {
		let x = self.get_item(index)?;
		let y = matrix::slice(&self.gestures, 0, index, index + 1)?;
		Ok(Sample::new_with_label(x, y))
	}
}

fn is_sequence_member(name: &str) -> bool {
	let parts = name.split('/').collect::<Vec<_>>();
	parts.len() == 4
		&& parts[0] == "gestures-dataset"
		&& parts[1].starts_with('U')
		&& parts[3].ends_with(".txt")
}

fn parse_sequence(name: &str, data: &[u8]) -> Result<RawSequence> {
	let parts = name.split('/').collect::<Vec<_>>();
	if parts.len() != 4 {
		return Err(Error::data_loss(format!(
			"smartwatch_gestures member '{name}' does not use the U<participant>/<gesture>/<attempt>.txt layout"
		)));
	}
	let participant_text = parts[1].strip_prefix('U').ok_or_else(|| {
		Error::data_loss(format!(
			"smartwatch_gestures member '{name}' lacks a U participant directory"
		))
	})?;
	let participant = parse_u8(participant_text, name, "participant")?;
	let gesture_dir = parse_u8(parts[2], name, "gesture")?;
	if !(1..=20).contains(&gesture_dir) {
		return Err(Error::data_loss(format!(
			"smartwatch_gestures member '{name}' gesture {gesture_dir} is outside 1..=20"
		)));
	}
	let attempt_text = parts[3].strip_suffix(".txt").ok_or_else(|| {
		Error::data_loss(format!(
			"smartwatch_gestures member '{name}' is not a .txt member"
		))
	})?;
	let attempt = parse_u8(attempt_text, name, "attempt")?;
	let key = u32::from(participant)
		.checked_mul(10_000)
		.and_then(|value| value.checked_add(u32::from(gesture_dir) * 100 + u32::from(attempt)))
		.ok_or_else(|| {
			Error::data_loss(format!(
				"smartwatch_gestures member '{name}' key overflows u32"
			))
		})?;

	let text = std::str::from_utf8(data)
		.map_err(|_| Error::data_loss(format!("smartwatch_gestures member '{name}' is not UTF-8")))?;
	let mut rows = Vec::new();
	for (line_index, line) in text.lines().enumerate() {
		if line.trim().is_empty() {
			continue;
		}
		let fields = line.split_whitespace().collect::<Vec<_>>();
		if fields.len() != SERIES_WIDTH {
			return Err(Error::data_loss(format!(
				"smartwatch_gestures member '{name}' row {line_index} carries {} fields, expected {SERIES_WIDTH}",
				fields.len()
			)));
		}
		let integer = |index: usize| -> Result<u64> {
			fields[index].parse::<u64>().map_err(|_| {
				Error::data_loss(format!(
					"smartwatch_gestures member '{name}' row {line_index} field {index} is not u64"
				))
			})
		};
		let acceleration = |index: usize| -> Result<f32> {
			fields[index].parse::<f32>().map_err(|_| {
				Error::data_loss(format!(
					"smartwatch_gestures member '{name}' row {line_index} field {index} is not f32"
				))
			})
		};
		rows.push(RawRow {
			time_millis: integer(0)?,
			time_nanos: integer(1)?,
			time_event: integer(2)?,
			acceleration: [acceleration(3)?, acceleration(4)?, acceleration(5)?],
		});
	}
	if rows.is_empty() {
		return Err(Error::data_loss(format!(
			"smartwatch_gestures member '{name}' carries no event rows"
		)));
	}
	let first = &rows[0];
	Ok(RawSequence {
		info: SmartwatchGestureInfo {
			key,
			path: name.to_string(),
			participant,
			attempt,
			gesture: gesture_dir - 1,
			length: rows.len(),
			start_time_millis: first.time_millis,
			start_time_nanos: first.time_nanos,
			start_time_event: first.time_event,
		},
		rows,
	})
}

fn parse_u8(text: &str, path: &str, field: &str) -> Result<u8> {
	text.parse::<u8>().map_err(|_| {
		Error::data_loss(format!(
			"smartwatch_gestures member '{path}' {field} '{text}' is not u8"
		))
	})
}

fn checked_elapsed(start: u64, current: u64, path: &str, column: &str) -> Result<u64> {
	current.checked_sub(start).ok_or_else(|| {
		Error::data_loss(format!(
			"smartwatch_gestures member '{path}' {column} decreases within a sequence"
		))
	})
}

fn elapsed_millis(start: u64, current: u64, path: &str, column: &str) -> Result<f32> {
	let elapsed = checked_elapsed(start, current, path, column)?;
	if elapsed > EXACT_F32_INTEGER {
		return Err(Error::data_loss(format!(
			"smartwatch_gestures member '{path}' {column} elapsed milliseconds exceed exact F32 integer range"
		)));
	}
	Ok(elapsed as f32)
}

fn elapsed_nanos_as_millis(start: u64, current: u64, path: &str, column: &str) -> Result<f32> {
	let elapsed = checked_elapsed(start, current, path, column)?;
	if elapsed > (1_u64 << 53) {
		return Err(Error::data_loss(format!(
			"smartwatch_gestures member '{path}' {column} elapsed nanoseconds exceed exact F64 integer range"
		)));
	}
	Ok((elapsed as f64 / NANOS_PER_MILLISECOND) as f32)
}
