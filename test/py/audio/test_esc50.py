"""esc50 Python wrapper contract — mirrors the Rust device test."""

from oads.audio import Esc50


def test_esc50_decodes_clips_lazily(engine):
	dataset = Esc50.load(engine=engine, progress=False)
	assert len(dataset) == 2000
	assert len(dataset.classes) == 50
	assert dataset.classes[0] == "dog"
	assert dataset.labels.shape == [2000]
	assert dataset.folds.shape == [2000]
	assert dataset.esc10.shape == [2000]
	assert dataset.lengths.shape == [2000]

	assert dataset.clip_id(0) == "1-100032-A-0"

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
