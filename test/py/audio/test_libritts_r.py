"""libritts_r Python wrapper contract — mirrors the Rust device test."""

from oads.audio import LibrittsR


def test_libritts_r_decodes_dev_clean(engine):
	dataset = LibrittsR.load(engine=engine, split="validation", progress=False)
	assert len(dataset) == 5736
	assert dataset.speaker_ids.shape[0] == len(dataset)
	assert dataset.transcripts.shape[0] == len(dataset)

	file, split, speaker = dataset.clip_id(0)
	assert split == "dev-clean"

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
