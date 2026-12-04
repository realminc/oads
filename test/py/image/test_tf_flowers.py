"""tf_flowers Python wrapper contract — mirrors the Rust device test."""

from oads.image import TfFlowers


def test_tf_flowers_indexes_and_decodes_lazily(engine):
	dataset = TfFlowers.load(engine=engine, size=(224, 224), progress=False)
	assert len(dataset) == 3_670
	assert list(dataset.classes) == ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
	assert dataset.labels.shape == [3_670]

	item = dataset.get_item(0)
	assert item.shape == [3, 224, 224]
	x, y = dataset.get_sample(3_669)
	assert x.shape == [3, 224, 224]
	assert y.shape == [1]
