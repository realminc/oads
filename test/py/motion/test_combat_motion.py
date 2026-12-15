"""CombatMotionProcessed and CombatMotionRaw clip contract."""

import pytest

from oads.motion import CombatMotion, CombatMotionRaw


def test_combat_motion_train_split_clips_and_metadata(engine):
	dataset = CombatMotion.load(engine=engine, split="train", count=8, progress=False)
	assert len(dataset) == 8
	assert dataset.motions.shape[1] == 263
	assert dataset.joints.shape[1] == 66
	assert dataset.motions.shape[0] == dataset.joints.shape[0]
	assert dataset.clip_lengths.shape == [8]
	assert dataset.split_masks.shape == [8, 4]
	assert dataset.mean.shape == [263]
	assert dataset.std.shape == [263]
	assert int(sum(dataset.clip_lengths.read_f32())) == dataset.motions.shape[0]

	record = dataset.record(0)
	assert record["clip_id"] == "CMP000001"
	assert record["splits"] == [True, False, False, True]
	assert len(record["captions"]) == 3
	assert record["captions"][0]["text"] == (
		"a man Idle ,root motion get In-Place,Steady and Uniform Speed."
	)
	assert record["captions"][0]["tagged"].startswith("a/DET")
	assert record["captions"][0]["range_seconds"] is None

	first = dataset.motion(0)
	assert first.shape == [record["frames"], 263]
	x, y = dataset.get_sample(0)
	assert x.shape[1] == 263
	assert y.shape[1] == 66
	assert len(dataset.captions(0)) == 3
	with pytest.raises(IndexError):
		dataset.motion(8)


def test_combat_motion_raw_train_split_clips_and_metadata(engine):
	dataset = CombatMotionRaw.load(engine=engine, split="train", count=8, progress=False)
	assert len(dataset) == 8
	assert dataset.motions.shape[1] == 263
	assert dataset.joints.shape[1] == 66
	assert dataset.clip_lengths.shape == [8]
	assert dataset.split_masks.shape == [8, 4]

	record = dataset.record(0)
	assert record["clip_id"] == "CMR000002"
	assert record["splits"] == [True, False, False, True]
	assert len(record["captions"]) == 1
	assert record["captions"][0]["range_seconds"] is None

	first = dataset.motion(0)
	assert first.shape == [record["frames"], 263]
	x, y = dataset.get_sample(0)
	assert y.shape[1] == 66
