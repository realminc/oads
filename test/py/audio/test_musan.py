"""musan Python wrapper contract — mirrors the Rust device test."""

from oads.audio import Musan


def test_musan_decodes_clips_lazily(engine):
	dataset = Musan.load(engine=engine, progress=False)
	assert len(dataset) > 1900
	assert dataset.kinds.shape[0] == len(dataset)
	assert dataset.sources.shape[0] == len(dataset)
	assert dataset.lengths.shape[0] == len(dataset)
	assert len(dataset.source_names) >= 4

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
