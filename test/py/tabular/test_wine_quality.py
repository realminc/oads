"""UCI Wine Quality pack coverage through the Python bindings."""

import pytest

from oads.tabular import WineQualityRed, WineQualityWhite


@pytest.mark.parametrize(
	("loader", "rows", "first_feature", "score"),
	[(WineQualityRed, 1599, 7.4, 5.0), (WineQualityWhite, 4898, 7.0, 6.0)],
)
def test_wine_quality_scores_use_original_scale(engine, loader, rows, first_feature, score):
	dataset = loader.load(engine=engine, normalize=False, progress=False)
	assert dataset.features.shape == [rows, 11]
	assert dataset.labels.shape == [rows]
	features, quality = dataset.get_sample(0)
	assert features.read_f32()[0] == pytest.approx(first_feature)
	assert quality.read_f32() == [score]

	normalized = loader.load(engine=engine, progress=False)
	features, quality = normalized.get_sample(0)
	assert all(0 <= value <= 1 for value in features.read_f32())
	assert quality.read_f32() == [score]
