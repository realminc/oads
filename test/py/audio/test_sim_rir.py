"""sim_rir Python wrapper contract — mirrors the Rust device test."""

from oads.audio import SimRir


def test_sim_rir_decodes_clips_lazily(engine):
	dataset = SimRir.load(engine=engine, progress=False)
	assert len(dataset) == 120_000
	assert dataset.rooms.shape[0] == len(dataset)
	assert dataset.sample_rates.shape[0] == len(dataset)
	assert dataset.lengths.shape[0] == len(dataset)
	assert len(dataset.room_names) == 3

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
