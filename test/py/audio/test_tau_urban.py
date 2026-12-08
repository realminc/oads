"""tau_urban Python wrapper contract — mirrors the Rust device test."""

from oads.audio import TauUrban


def test_tau_urban_decodes_clips_lazily(engine):
	dataset = TauUrban.load(engine=engine, progress=False)
	assert len(dataset) == 23_035
	assert dataset.scenes.shape[0] == len(dataset)
	assert dataset.devices.shape[0] == len(dataset)
	assert len(dataset.scene_names) == 10
	assert len(dataset.device_names) == 9

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
