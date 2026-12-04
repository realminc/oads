//! Read registered, locally prepared TFDS datasets as checked TFRecord streams.
//!
//! A prepared pack uses TFDS's versioned layout and preserves every serialized
//! Example field. Callers supply the prepared files. No TensorFlow runtime
//! or GPU is needed to read them.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use oa::{Error, Result};
use serde::Deserialize;
use serde_json::Value;

use crate::core::tfrecord::read_verified_record;

mod example;

const CATALOG: &str = include_str!("prepared/catalog.json");
const SHARD_TEMPLATE: &str = "{DATASET}-{SPLIT}.{FILEFORMAT}-{SHARD_X_OF_Y}";

/// One registered TFDS release and its official split row counts.
#[derive(Debug, Deserialize)]
pub struct PreparedPack {
	/// TFDS dataset identifier.
	pub name: String,
	/// Pinned version of the unconfigured builder.
	pub version: String,
	/// Expected record counts indexed by split name.
	pub splits: BTreeMap<String, u64>,
}

/// Prepared packs in name order.
#[must_use]
pub fn catalog() -> &'static [PreparedPack] {
	static PACKS: OnceLock<Vec<PreparedPack>> = OnceLock::new();
	PACKS.get_or_init(|| serde_json::from_str(CATALOG).expect("valid prepared pack catalog"))
}

/// One serialized TensorFlow Example field, before connector-specific decoding.
#[derive(Debug, PartialEq)]
pub enum Feature {
	/// Byte strings, including UTF-8 text or encoded images.
	Bytes(Vec<Vec<u8>>),
	/// Float32 values.
	Float(Vec<f32>),
	/// Signed 64-bit integers.
	Int64(Vec<i64>),
	/// A feature message without a value kind.
	Unset,
}

/// Flattened feature paths and their exact TF Example values.
pub type Record = BTreeMap<String, Feature>;

/// A registered prepared TFDS release on the local filesystem.
pub struct PreparedDataset {
	pack: &'static PreparedPack,
	directory: PathBuf,
	shards: BTreeMap<String, Vec<u64>>,
	schema: Option<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Metadata {
	name: String,
	version: String,
	#[serde(default)]
	config_name: String,
	#[serde(default)]
	file_format: Option<String>,
	splits: Vec<Split>,
	schema: Option<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Split {
	name: String,
	shard_lengths: Vec<Value>,
	filepath_template: Option<String>,
}

impl PreparedDataset {
	/// Open `root/<dataset>/<version>` and validate its metadata against the catalog.
	///
	/// Legacy metadata without `fileFormat` uses TFDS's historical TFRecord naming.
	///
	/// # Errors
	///
	/// Returns errors for an unknown pack, missing or malformed metadata,
	/// a non-TFRecord export, or a version or split mismatch.
	pub fn open(root: &Path, name: &str) -> Result<Self> {
		let packs = catalog();
		let index = packs
			.binary_search_by(|pack| pack.name.as_str().cmp(name))
			.map_err(|_| Error::not_found(format!("unknown prepared TFDS pack '{name}'")))?;
		let pack = &packs[index];
		let directory = root.join(&pack.name).join(&pack.version);
		let metadata: Metadata = read_json(&directory.join("dataset_info.json"))?;
		if metadata.name != pack.name
			|| metadata.version != pack.version
			|| !metadata.config_name.is_empty()
		{
			return Err(Error::data_loss(format!(
				"TFDS metadata identity disagrees with {} {}",
				pack.name, pack.version
			)));
		}
		if metadata
			.file_format
			.as_deref()
			.is_some_and(|format| format != "tfrecord")
		{
			return Err(Error::invalid_argument(
				"prepared pack requires TFDS file_format='tfrecord'",
			));
		}
		let mut shards = BTreeMap::new();
		for split in metadata.splits {
			if split
				.filepath_template
				.as_deref()
				.is_some_and(|template| template != SHARD_TEMPLATE)
			{
				return Err(Error::invalid_argument(
					"prepared pack requires standard TFDS shard names",
				));
			}
			let sizes = split
				.shard_lengths
				.iter()
				.map(shard_count)
				.collect::<Result<Vec<_>>>()?;
			let count = sizes
				.iter()
				.try_fold(0u64, |sum, &count| sum.checked_add(count));
			if sizes.is_empty()
				|| count.as_ref() != pack.splits.get(&split.name)
				|| shards.insert(split.name, sizes).is_some()
			{
				return Err(Error::data_loss(format!(
					"TFDS split metadata disagrees with {}",
					pack.name
				)));
			}
		}
		if shards.len() != pack.splits.len() {
			return Err(Error::data_loss(format!(
				"TFDS split inventory disagrees with {}",
				pack.name
			)));
		}
		let feature_file = directory.join("features.json");
		let schema = match fs::read(&feature_file) {
			Ok(bytes) => Some(parse_json(&bytes, &feature_file)?),
			Err(error) if error.kind() == std::io::ErrorKind::NotFound => metadata.schema,
			Err(error) => return Err(Error::io("read TFDS features.json", error)),
		};
		Ok(Self {
			pack,
			directory,
			shards,
			schema,
		})
	}

	/// Pinned pack identity and split counts.
	#[must_use]
	pub const fn pack(&self) -> &'static PreparedPack {
		self.pack
	}

	/// TFDS feature connector metadata, or the inline schema for legacy exports.
	#[must_use]
	pub const fn feature_schema(&self) -> Option<&Value> {
		self.schema.as_ref()
	}

	/// Open an iterator in physical shard order.
	///
	/// Shards open on demand. A complete walk verifies each shard's row count
	/// and both CRC32C checksums on every frame.
	///
	/// # Errors
	///
	/// Returns an error when `split` is absent. I/O and integrity errors are
	/// yielded by the iterator.
	pub fn records(&self, split: &str) -> Result<Records> {
		let sizes = self
			.shards
			.get(split)
			.ok_or_else(|| Error::invalid_argument(format!("unknown TFDS split '{split}'")))?;
		let total = sizes.len();
		let shards = sizes
			.iter()
			.enumerate()
			.map(|(index, &rows)| {
				let name = format!(
					"{}-{split}.tfrecord-{index:05}-of-{total:05}",
					self.pack.name
				);
				(self.directory.join(name), rows)
			})
			.collect::<Vec<_>>()
			.into_iter();
		Ok(Records {
			shards,
			current: None,
			failed: false,
		})
	}
}

fn shard_count(value: &Value) -> Result<u64> {
	value
		.as_u64()
		.or_else(|| value.as_str()?.parse().ok())
		.ok_or_else(|| Error::data_loss("invalid TFDS shard row count"))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
	let bytes = fs::read(path).map_err(|error| Error::io("read TFDS metadata", error))?;
	parse_json(&bytes, path)
}

fn parse_json<T: serde::de::DeserializeOwned>(bytes: &[u8], path: &Path) -> Result<T> {
	serde_json::from_slice(bytes).map_err(|error| {
		let file = path
			.file_name()
			.and_then(OsStr::to_str)
			.unwrap_or("metadata");
		Error::data_loss(format!("invalid TFDS {file}: {error}"))
	})
}

struct Shard {
	reader: BufReader<File>,
	bytes: u64,
	rows: u64,
}

/// Streaming iterator over a prepared split. An error ends the walk.
pub struct Records {
	shards: std::vec::IntoIter<(PathBuf, u64)>,
	current: Option<Shard>,
	failed: bool,
}

impl Records {
	fn read_next(&mut self) -> Result<Option<Record>> {
		loop {
			if let Some(shard) = &mut self.current {
				match (shard.bytes, shard.rows) {
					(0, 0) => self.current = None,
					(0, _) | (_, 0) => {
						return Err(Error::data_loss(
							"TFRecord shard row count disagrees with metadata",
						));
					}
					_ => {
						let bytes = read_verified_record(&mut shard.reader, &mut shard.bytes)?;
						shard.rows -= 1;
						return example::decode(&bytes).map(Some);
					}
				}
			} else {
				let Some((path, rows)) = self.shards.next() else {
					return Ok(None);
				};
				let file =
					File::open(path).map_err(|error| Error::io("open prepared TFRecord shard", error))?;
				let bytes = file
					.metadata()
					.map_err(|error| Error::io("stat prepared TFRecord shard", error))?
					.len();
				self.current = Some(Shard {
					reader: BufReader::new(file),
					bytes,
					rows,
				});
			}
		}
	}
}

impl Iterator for Records {
	type Item = Result<Record>;

	fn next(&mut self) -> Option<Self::Item> {
		if self.failed {
			return None;
		}
		match self.read_next() {
			Ok(record) => record.map(Ok),
			Err(error) => {
				self.failed = true;
				Some(Err(error))
			}
		}
	}
}
