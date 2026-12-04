"""malaria Python wrapper contract — mirrors the Rust device test."""

from oads.image import Malaria


def test_malaria_indexes_and_decodes_lazily(engine):
	dataset = Malaria.load(engine=engine, size=(64, 64), progress=False)
	assert len(dataset) == 27_558
	assert list(dataset.classes) == ["Parasitized", "Uninfected"]
	assert dataset.labels.shape == [27_558]
	assert dataset.get_item(0).shape == [3, 64, 64]
