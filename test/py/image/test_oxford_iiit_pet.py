"""oxford_iiit_pet Python wrapper contract — mirrors the Rust device test."""

import oa

from oads.image import OxfordIiitPet


def test_oxford_iiit_pet_matches_tfds_split_and_fields(engine):
	dataset = OxfordIiitPet.load(engine=engine, size=(224, 224), progress=False)
	assert len(dataset) == 3_680
	assert len(dataset.classes) == 37
	assert dataset.labels.shape == [3_680]

	# Upstream trainval.txt opens with Abyssinian_100/101/102: class 1,
	# species cat. TFDS zero-bases both columns.
	assert dataset.file_name(0) == "Abyssinian_100.jpg"
	assert dataset.file_name(1) == "Abyssinian_101.jpg"
	assert dataset.species_at(0) == 0
	assert dataset.label(0) == 0

	# Train species membership is 1,188 cats and 2,492 dogs upstream.
	cats = sum(1 for row in range(len(dataset)) if dataset.species_at(row) == 0)
	assert cats == 1_188

	# Abyssinian_100.xml: 394x500, box (151, 71, 335, 267), normalized.
	bbox = dataset.head_bbox(0)
	assert abs(bbox[0] - 0.142) < 1e-6
	assert abs(bbox[1] - 0.38324873) < 1e-6
	assert abs(bbox[2] - 0.534) < 1e-6
	assert abs(bbox[3] - 0.85025381) < 1e-6

	# Every train sample carries a trimap in OA unit scaling.
	trimap = dataset.trimap(0)
	assert trimap.format == "gray"
	pixels = trimap.as_matrix().read_f32()
	scaled = {round(value * 255) for value in pixels}
	assert scaled <= {1, 2, 3}
	assert len(scaled) == 3

	item = dataset.get_item(0)
	assert item.shape == [3, 224, 224]
	x, y = dataset.get_sample(3_679)
	assert x.shape == [3, 224, 224]
	assert y.shape == [1]


def test_oxford_iiit_pet_test_split_carries_no_head_boxes(engine):
	dataset = OxfordIiitPet.load(engine=engine, split="test", progress=False)
	assert len(dataset) == 3_669
	assert dataset.file_name(0) == "Abyssinian_201.jpg"
	assert dataset.species_at(0) == 0
	assert dataset.head_bbox(0) == (0.0, 0.0, 0.0, 0.0)
	cats = sum(1 for row in range(len(dataset)) if dataset.species_at(row) == 0)
	assert cats == 1_183
