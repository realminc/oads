"""rirs_noises Python wrapper contract — mirrors the Rust device test."""

from oads.audio import RirsNoises


def test_rirs_noises_decodes_members_lazily(engine):
	dataset = RirsNoises.load(engine=engine, progress=False)
	assert len(dataset) > 60000
	assert dataset.kinds.shape[0] == len(dataset)
	assert dataset.lengths.shape[0] == len(dataset)
	assert len(dataset.kind_names) >= 3

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
