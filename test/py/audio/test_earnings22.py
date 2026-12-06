"""earnings22 Python wrapper contract — mirrors the Rust device test."""

from oads.audio import Earnings22


def test_earnings22_decodes_corpus(engine):
	dataset = Earnings22.load(engine=engine, progress=False)
	assert len(dataset) == 125
	assert len(dataset.dialects) == 4
	assert len(dataset.countries) == 27
	assert dataset.labels.shape[0] == 125
	assert dataset.country_ids.shape[0] == 125
	assert dataset.sample_rates.shape[0] == 125
	assert dataset.channels.shape[0] == 125
	assert dataset.transcripts.shape[0] == 125

	rates = dataset.sample_rates.read_f32()
	assert min(rates) >= 8000.0
	channels = dataset.channels.read_f32()
	assert channels.count(2.0) == 44
	eval_flags = dataset.eval.read_f32()
	assert eval_flags.count(1.0) == 10

	assert dataset.clip_id(0) == "4468679"
	assert rates[0] == 16000.0
	assert channels[0] == 2.0
	assert eval_flags[0] == 0.0

	tokens = dataset.tokens(0)
	assert len(tokens) > 5000
	assert tokens[0][0] == "Good"
	assert tokens[0][1] == 0
	assert tokens[1][0] == "morning"

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 2
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 2
	assert y.shape == [1]
