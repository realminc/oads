"""math_qa Python wrapper contract — mirrors the Rust device test."""

from oads.text import MathQa


def test_math_qa_decodes_fields_and_labels(engine):
	train = MathQa.load(engine=engine, split="train", progress=False)
	assert len(train) == 29837
	assert train.field(0).shape[0] == 29837
	assert train.labels is not None

	x, y = train.get_sample(0)
	assert x.shape[0] == 1
	assert y.shape == [1]

	validation = MathQa.load(engine=engine, split="validation", progress=False)
	assert len(validation) == 4475
	test = MathQa.load(engine=engine, split="test", progress=False)
	assert len(test) == 2985
