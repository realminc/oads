"""fsd50k Python wrapper contract — mirrors the Rust device test."""

from oads.audio import Fsd50k


def test_fsd50k_decodes_clips_lazily(engine):
	dataset = Fsd50k.load(engine=engine, progress=False)
	assert len(dataset) == 51_197
	assert dataset.splits.shape[0] == len(dataset)
	assert dataset.licenses.shape[0] == len(dataset)
	assert "CC0-1.0" in dataset.license_names

	waveform = dataset.get_item(0)
	assert waveform.shape[1] == dataset.lengths.read_f32()[0]
	assert len(dataset.tags(0)) > 0
	x, y = dataset.get_sample(0)
	assert y.shape == [1]
