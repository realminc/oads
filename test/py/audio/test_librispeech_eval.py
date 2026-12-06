"""librispeech_eval Python wrapper contract — mirrors the Rust device test."""

from oads.audio import LibrispeechEval


def test_librispeech_eval_decodes_test_clean(engine):
	dataset = LibrispeechEval.load(engine=engine, split="test", progress=False)
	assert len(dataset) == 2620
	assert dataset.speaker_ids.shape[0] == len(dataset)
	assert dataset.transcripts.shape[0] == len(dataset)

	file, split, speaker = dataset.clip_id(0)
	assert file == "6930-75918-0000"
	assert split == "test-clean"
	assert speaker == "6930"

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
