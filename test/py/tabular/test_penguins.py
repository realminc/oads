"""Device-side Palmer Penguins dataset contract."""

import oads


def test_penguins_loads_and_collates(engine):
	dataset = oads.Penguins.load(engine)
	assert len(dataset) == 334
	assert list(dataset.features.shape) == [334, 4]
	labels = dataset.labels.read_f32()
	assert [sum(v == i for v in labels) for i in range(3)] == [146, 68, 120]
	features = dataset.features.read_f32()
	assert all(0.0 <= v <= 1.0 for v in features)
	assert len(oads.Penguins.SPECIES) == 3
	x, y = dataset.get_sample(0)
	assert list(x.shape) == [4]
