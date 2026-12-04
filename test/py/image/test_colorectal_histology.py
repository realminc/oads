"""colorectal_histology Python wrapper contract — mirrors the Rust device test."""

from oads.image import ColorectalHistology


def test_colorectal_histology_indexes_and_decodes_lazily(engine):
	dataset = ColorectalHistology.load(engine=engine, size=(64, 64), progress=False)
	assert len(dataset) == 5_000
	assert len(dataset.classes) == 8
	assert dataset.classes[0] == "01_TUMOR"
	assert dataset.labels.shape == [5_000]
	assert dataset.get_item(0).shape == [3, 64, 64]
