"""efron_morris75 Python wrapper contract — mirrors the Rust device test."""

from oads.tabular.efron_morris75 import FIELDS, EfronMorris75


def test_efron_morris75_decodes_players_and_fields(engine):
	dataset = EfronMorris75.load(engine=engine, progress=False)
	assert len(dataset) == 18
	assert dataset.features.shape == [18, 8]
	assert len(FIELDS) == 8
	assert dataset.names[0] == "Roberto Clemente"

	x, y = dataset.get_sample(0)
	assert x.shape == [1, 8]
	assert y is None
