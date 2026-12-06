"""earnings21 Python wrapper contract — mirrors the Rust device test."""

from oads.audio import Earnings21


def test_earnings21_decodes_corpus(engine):
	dataset = Earnings21.load(engine=engine, progress=False)
	assert len(dataset) == 44
	assert len(dataset.sectors) == 9
	assert dataset.labels.shape[0] == 44
	assert dataset.durations.shape[0] == 44
	assert dataset.sample_rates.shape[0] == 44
	assert dataset.transcripts.shape[0] == 44

	rates = dataset.sample_rates.read_f32()
	assert min(rates) >= 8000.0
	assert 24000.0 in rates
	eval_flags = dataset.eval.read_f32()
	assert eval_flags.count(1.0) == 11

	assert dataset.clip_id(0) == "4320211"
	assert rates[0] == 24000.0
	assert eval_flags[0] == 1.0

	tokens = dataset.tokens(0)
	assert len(tokens) > 5000
	assert tokens[0][0] == "Good"
	assert tokens[0][1] == 0
	assert tokens[1][0].startswith("morning")

	waveform = dataset.get_item(0)
	assert waveform.shape[0] == 1
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]
