"""Device-side CMATERdb dataset contract."""

import oads


def test_cmaterdb_loads_bangla_train_and_test(engine):
	train = oads.Cmaterdb.load(engine)
	assert len(train) == 5_000
	assert list(train.images.shape) == [5_000, 3, 32, 32]
	labels = train.labels.read_f32()
	assert all(v == int(v) and 0 <= v <= 9 for v in labels)
	x, _ = train.get_sample(0)
	assert list(x.shape) == [3, 32, 32]

	test = oads.Cmaterdb.load(engine, split="test")
	assert len(test) == 1_000
	assert list(test.images.shape) == [1_000, 3, 32, 32]
