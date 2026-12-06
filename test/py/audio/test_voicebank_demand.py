"""voicebank_demand Python wrapper contract — mirrors the Rust device test."""

from oads.audio import VoicebankDemand


def test_voicebank_demand_pairs_noisy_with_aligned_clean(engine):
	dataset = VoicebankDemand.load(engine=engine, progress=False)
	assert len(dataset) == 12396
	assert len(dataset.speaker_names) == 30
	assert dataset.splits.shape == [12396]
	assert dataset.speakers.shape == [12396]
	assert dataset.lengths.shape == [12396]

	x, y = dataset.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == x.shape
