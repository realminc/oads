"""Read a local prepared TFDS shard through the shared native iterator."""

import json
import struct

import pytest

from oads.prepared import PreparedDataset, catalog


def _masked_crc32c(data):
	crc = 0xFFFFFFFF
	for byte in data:
		crc ^= byte
		for _ in range(8):
			crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
	crc ^= 0xFFFFFFFF
	return struct.pack("<I", (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF)


def test_prepared_catalog_and_stream(tmp_path):
	packs = catalog()
	assert len(packs) >= 86
	name = "aflw2k3d"
	pack = packs[name]
	directory = tmp_path / name / pack["version"]
	directory.mkdir(parents=True)
	(directory / "dataset_info.json").write_text(json.dumps({
		"name": name,
		"version": pack["version"],
		"fileFormat": "tfrecord",
		"splits": [{"name": "train", "shardLengths": [str(pack["splits"]["train"])]}],
	}))
	(directory / "features.json").write_text('{"fixture": true}')
	payload = bytes.fromhex(
		"0a520a150a0474657874120d0a0b0a0568656c6c6f0a0200ff0a150a0573636f7265120c"
		"120a0a080000a03f000000c00a190a056c6162656c12101a0e0a0cf7ffffffffffffffff01"
		"e8070a070a05756e736574"
	)
	length = struct.pack("<Q", len(payload))
	(directory / f"{name}-train.tfrecord-00000-of-00001").write_bytes(
		length + _masked_crc32c(length) + payload + _masked_crc32c(payload)
	)
	dataset = PreparedDataset.open(tmp_path, name)
	assert dataset.name == name
	assert dataset.splits == {"train": 2000}
	assert json.loads(dataset.feature_schema_json) == {"fixture": True}
	cursor = dataset.records("train")
	assert next(cursor) == {"text": [b"hello", b"\x00\xff"], "label": [-9, 1000], "score": [1.25, -2.0], "unset": None}
	with pytest.raises(ValueError, match="row count"):
		next(cursor)
	with pytest.raises(StopIteration):
		next(cursor)
