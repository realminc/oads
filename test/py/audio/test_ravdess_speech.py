"""ravdess_speech Python wrapper contract — mirrors the Rust device test."""

from oads.audio import RavdessSpeech


def test_ravdess_speech_decodes_clips_lazily(engine):
	dataset = RavdessSpeech.load(engine=engine, progress=False)
	assert len(dataset) == 1440
	assert len(dataset.emotions) == 8
	assert dataset.labels.shape == [1440]
	assert dataset.actors.shape == [1440]
	assert dataset.lengths.shape == [1440]

	assert dataset.clip_id(0) == "03-01-01-01-01-01-01"

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
