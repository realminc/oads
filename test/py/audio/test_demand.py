"""demand Python wrapper contract — mirrors the Rust device test."""

from oads.audio import Demand


def test_demand_decodes_channels_lazily(engine):
	dataset = Demand.load(engine=engine, progress=False)
	assert len(dataset) > 500
	assert dataset.environments.shape[0] == len(dataset)
	assert dataset.channels.shape[0] == len(dataset)
	assert dataset.sample_rates.shape[0] == len(dataset)
	assert len(dataset.env_names) == 18

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
