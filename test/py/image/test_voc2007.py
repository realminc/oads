"""voc2007 Python wrapper contract — mirrors the Rust device test."""

import pytest

from oads.image import Voc2007


def test_voc2007_indexes_and_decodes_lazily(engine):
	dataset = Voc2007.load(engine=engine, progress=False)
	assert len(dataset) == 2_501
	assert len(dataset.classes) == 20
	assert dataset.classes[0] == "aeroplane"

	# Match the official XML for the first training sample, 000012.
	assert dataset.path(0).name == "000012.jpg"
	x, y = dataset.get_sample(0)
	assert x.shape == [3, 333, 500]
	assert y.shape == [1, 5]
	assert dataset.classes[6] == "car"
	assert list(y.read_f32()) == [156.0, 97.0, 351.0, 270.0, 6.0]

	x, y = dataset.get_sample(-1)
	assert x.shape == dataset.get_item(2_500).shape
	assert list(y.read_f32()) == list(dataset.boxes_at(2_500).read_f32())
	with pytest.raises(IndexError):
		dataset.boxes_at(len(dataset))
	with pytest.raises(IndexError):
		dataset.boxes_at(-len(dataset) - 1)
