"""Device-side PneumoniaMNIST dataset contract."""

import oads


def test_official_splits_decode_and_collate(engine):
	for split, rows, normal, first_label, pixels in [
		("train", 4708, 1214, 1, [92, 108, 83, 163, 206, 139]),
		("validation", 524, 135, 1, [88, 81, 130, 125, 154, 117]),
		("test", 624, 234, 1, [62, 19, 154, 126, 191, 132]),
	]:
		dataset = oads.PneumoniaMnist.load(
			engine, split=split, normalize=False
		)
		assert len(dataset) == rows
		assert list(dataset.images.shape) == [rows, 1, 28, 28]
		assert list(dataset.labels.shape) == [rows]
		labels = dataset.labels.read_f32()
		assert labels.count(0) == normal
		assert labels.count(1) == rows - normal
		assert labels[0] == first_label
		image = dataset.get_item(0).read_f32()
		assert [image[i] for i in (0, 1, 10, 100, 377, 783)] == pixels

	train = oads.PneumoniaMnist.load(engine)
	x, y = train.get_sample(0)
	assert list(x.shape) == [1, 28, 28]
	assert list(y.shape) == [1]
	assert all(0.0 <= v <= 1.0 for v in train.images.read_f32())
	assert oads.PneumoniaMnist.NAMES == ("Normal", "Pneumonia")
