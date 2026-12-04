"""Device-side BCCD detection contract."""

import oads


def test_bccd_indexes_official_splits(engine):
	train = oads.Bccd.load(engine)
	assert len(train) == 205
	assert list(train.classes) == ["Platelets", "RBC", "WBC"]
	boxes = train.boxes_at(0)
	assert boxes.shape[1] == 5
	test = oads.Bccd.load(engine, split="test")
	assert len(test) == 72
