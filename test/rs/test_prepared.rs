use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use oads::prepared::{Feature, PreparedDataset, PreparedPack, catalog};
use serde_json::json;

// Independently encoded TensorFlow Example with bytes, floats, signed ints,
// and a Feature message with no kind.
const EXAMPLE: &[u8] = b"\x0a\x52\x0a\x15\x0a\x04text\x12\x0d\x0a\x0b\x0a\x05hello\x0a\x02\0\xff\x0a\x15\x0a\x05score\x12\x0c\x12\x0a\x0a\x08\0\0\xa0\x3f\0\0\0\xc0\x0a\x19\x0a\x05label\x12\x10\x1a\x0e\x0a\x0c\xf7\xff\xff\xff\xff\xff\xff\xff\xff\x01\xe8\x07\x0a\x07\x0a\x05unset";

struct Scratch(PathBuf);

impl Scratch {
	fn new() -> Self {
		let timestamp = SystemTime::now()
			.duration_since(UNIX_EPOCH)
			.unwrap()
			.as_nanos();
		let path =
			std::env::temp_dir().join(format!("oads-prepared-{}-{timestamp}", std::process::id()));
		fs::create_dir(&path).unwrap();
		Self(path)
	}
}

impl Drop for Scratch {
	fn drop(&mut self) {
		fs::remove_dir_all(&self.0).unwrap();
	}
}

fn fixture(root: &Path, pack: &PreparedPack) -> PathBuf {
	let path = root.join(&pack.name).join(&pack.version);
	fs::create_dir_all(&path).unwrap();
	let splits = pack
		.splits
		.iter()
		.map(|(split, count)| json!({ "name": split, "shardLengths": [count.to_string()] }))
		.collect::<Vec<_>>();
	let info = json!({ "name": pack.name, "version": pack.version, "fileFormat": "tfrecord", "splits": splits });
	fs::write(path.join("dataset_info.json"), info.to_string()).unwrap();
	fs::write(path.join("features.json"), r#"{"fixture":true}"#).unwrap();
	path
}

fn frame() -> Vec<u8> {
	fn masked(data: &[u8]) -> [u8; 4] {
		let crc = data.iter().fold(!0u32, |crc, byte| {
			(0..8).fold(crc ^ u32::from(*byte), |value, _| {
				if value & 1 == 0 {
					value >> 1
				} else {
					(value >> 1) ^ 0x82f6_3b78
				}
			})
		});
		(!crc)
			.rotate_right(15)
			.wrapping_add(0xa282_ead8)
			.to_le_bytes()
	}
	let length = (EXAMPLE.len() as u64).to_le_bytes();
	[
		length.as_slice(),
		&masked(&length),
		EXAMPLE,
		&masked(EXAMPLE),
	]
	.concat()
}

#[test]
fn all_prepared_packs_open_and_read_through_the_registered_route() -> oa::Result<()> {
	let root = Scratch::new();
	let packs = catalog();
	assert!(packs.len() >= 86);
	for pair in packs.windows(2) {
		assert!(pair[0].name < pair[1].name);
	}
	let frame = frame();
	for pack in packs {
		assert!(
			oads::decode::manifest(&pack.name).is_err(),
			"duplicate manifest-backed pack {}",
			pack.name
		);
		let path = fixture(&root.0, pack);
		let dataset = PreparedDataset::open(&root.0, &pack.name)?;
		assert_eq!(dataset.pack().version, pack.version);
		assert_eq!(dataset.feature_schema(), Some(&json!({ "fixture": true })));
		for (split, &count) in &pack.splits {
			let shard = path.join(format!("{}-{split}.tfrecord-00000-of-00001", pack.name));
			fs::write(shard, if count == 0 { &[][..] } else { &frame }).unwrap();
			let mut records = dataset.records(split)?;
			if count == 0 {
				assert!(records.next().is_none());
				continue;
			}
			let record = records.next().expect("fixture frame")?;
			assert_eq!(
				record.get("text"),
				Some(&Feature::Bytes(vec![b"hello".to_vec(), vec![0, 255]]))
			);
			assert_eq!(record.get("score"), Some(&Feature::Float(vec![1.25, -2.0])));
			assert_eq!(record.get("label"), Some(&Feature::Int64(vec![-9, 1000])));
			assert_eq!(record.get("unset"), Some(&Feature::Unset));
			if count == 1 {
				assert!(records.next().is_none());
			} else {
				assert!(records.next().expect("truncated split").is_err());
				assert!(records.next().is_none());
			}
		}
	}
	Ok(())
}

#[test]
fn prepared_rejects_corrupt_frames_and_wrong_metadata() -> oa::Result<()> {
	let root = Scratch::new();
	let pack = &catalog()[0];
	let (split, _) = pack.splits.iter().next().unwrap();
	let directory = fixture(&root.0, pack);
	let mut invalid = frame();
	invalid[12] ^= 1;
	fs::write(
		directory.join(format!("{}-{split}.tfrecord-00000-of-00001", pack.name)),
		invalid,
	)
	.unwrap();
	let dataset = PreparedDataset::open(&root.0, &pack.name)?;
	let error = dataset.records(split)?.next().unwrap().unwrap_err();
	assert_eq!(error.kind(), oa::ErrorKind::DataLoss);
	assert!(error.to_string().contains("CRC32C"));

	let path = directory.join("dataset_info.json");
	let metadata = fs::read_to_string(&path)
		.unwrap()
		.replace("tfrecord", "array_record");
	fs::write(path, metadata).unwrap();
	assert!(PreparedDataset::open(&root.0, &pack.name).is_err());
	assert!(PreparedDataset::open(&root.0, "../escape").is_err());
	Ok(())
}

#[test]
#[ignore = "requires the TFDS-hosted aflw2k3d 1.0.0 export in OADS_PREPARED_TEST_ROOT"]
fn reads_official_aflw2k3d_shards() -> oa::Result<()> {
	let root = PathBuf::from(std::env::var_os("OADS_PREPARED_TEST_ROOT").unwrap());
	let dataset = PreparedDataset::open(&root, "aflw2k3d")?;
	assert!(dataset.feature_schema().is_some());
	let mut count = 0;
	for row in dataset.records("train")? {
		let record = row?;
		assert!(
			matches!(&record["image"], Feature::Bytes(values) if values.len() == 1 && values[0].starts_with(&[0xff, 0xd8]))
		);
		count += 1;
	}
	assert_eq!(count, 2_000);
	Ok(())
}
