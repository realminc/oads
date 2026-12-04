"""definite_pronoun_resolution Python wrapper — mirrors the Rust device test."""

from oads.text import DefinitePronounResolution


def test_definite_pronoun_resolution_decodes_records_and_labels(engine):
	train = DefinitePronounResolution.load(
		engine=engine, split="train", progress=False
	)
	assert len(train) == 1322
	assert train.field(0).shape[0] == 1322
	assert train.labels is not None

	x, y = train.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]

	test = DefinitePronounResolution.load(
		engine=engine, split="test", progress=False
	)
	assert len(test) == 564
