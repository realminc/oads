"""e2e_cleaned Python wrapper contract — mirrors the Rust device test."""

from oads.text import E2eCleaned


def test_e2e_cleaned_decodes_fields_and_fixed_flags(engine):
	train = E2eCleaned.load(engine=engine, split="train", progress=False)
	assert len(train) == 33525
	assert train.field(0).shape[0] == 33525
	assert train.labels is not None

	x, y = train.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]

	validation = E2eCleaned.load(
		engine=engine, split="validation", progress=False
	)
	assert len(validation) == 4299
	test = E2eCleaned.load(engine=engine, split="test", progress=False)
	assert len(test) == 4693
