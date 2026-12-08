"""musdb18 Python wrapper contract — mirrors the Rust device test."""

from oads.audio import Musdb18


def test_musdb18_decodes_stems_lazily(engine):
	dataset = Musdb18.load(engine=engine, progress=False)
	assert len(dataset) == 150
	assert dataset.splits.shape[0] == 150
	assert len(dataset.stem_names) == 5

	mixture = dataset.get_item(0)
	assert mixture.shape[0] == 2
	vocals = dataset.stem(0, "vocals")
	assert vocals.shape == mixture.shape
	x, y = dataset.get_sample(0)
	assert x.shape[0] == 2
	assert y.shape == [1]
