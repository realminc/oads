"""fleurs Python wrapper contract — mirrors the Rust device test."""

from oads.audio import Fleurs


def test_fleurs_decodes_train_split(engine):
	dataset = Fleurs.load(engine=engine, progress=False)
	assert len(dataset) > 2000
	assert dataset.speaker_ids.shape[0] == len(dataset)
	assert dataset.genders.shape[0] == len(dataset)
	assert dataset.transcripts.shape[0] == len(dataset)

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
