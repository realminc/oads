"""web_questions Python wrapper contract — mirrors the Rust device test."""

from oads.text import WebQuestions


def test_web_questions_decodes_qa_fields(engine):
	train = WebQuestions.load(engine=engine, split="train", progress=False)
	assert len(train) == 3778
	assert train.utterance.shape[0] == 3778
	assert train.target_value.shape[0] == 3778
	assert train.url.shape[0] == 3778

	row = train.get_item(0)
	assert row.shape[0] == 1
	assert row.shape[1] == (
		train.utterance.shape[1]
		+ train.target_value.shape[1]
		+ train.url.shape[1]
	)
	x, y = train.get_sample(0)
	assert y is None

	test = WebQuestions.load(engine=engine, split="test", progress=False)
	assert len(test) == 2032
