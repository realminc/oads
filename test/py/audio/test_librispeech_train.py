"""librispeech_train Python wrapper contract — mirrors the Rust device test."""

from oads.audio import LibrispeechTrain


def test_librispeech_train_decodes_clips_lazily(engine):
	dataset = LibrispeechTrain.load(engine=engine, progress=False)
	assert len(dataset) == 104014
	assert len(dataset.speakers) == 921
	assert dataset.speaker_ids.shape == [104014]
	assert dataset.lengths.shape == [104014]
	assert dataset.transcripts.shape[0] == 104014

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
