use oa::data::{Dataset, collate};
use oads::{WineQualityRed, WineQualityRedConfig, WineQualityWhite, WineQualityWhiteConfig};

#[test]
#[ignore = "requires network or cached Wine Quality packs"]
fn wine_quality_decodes_upstream_scores_and_normalizes_features() -> oa::Result<()> {
	let red = WineQualityRed::decode(&WineQualityRedConfig {
		normalize: false,
		..Default::default()
	})?;
	let white = WineQualityWhite::decode(&WineQualityWhiteConfig {
		normalize: false,
		..Default::default()
	})?;

	for (data, rows, first, first_score) in [
		(
			red,
			1_599,
			[
				7.4, 0.7, 0.0, 1.9, 0.076, 11.0, 34.0, 0.9978, 3.51, 0.56, 9.4,
			],
			5.0,
		),
		(
			white,
			4_898,
			[
				7.0, 0.27, 0.36, 20.7, 0.045, 45.0, 170.0, 1.001, 3.0, 0.45, 8.8,
			],
			6.0,
		),
	] {
		let features = data.matrix("features")?;
		let scores = data.matrix("labels")?;
		assert_eq!(features.shape, [rows, 11]);
		assert_eq!(features.values[..11], first);
		assert_eq!(scores.shape, [rows]);
		assert_eq!(scores.values[0], first_score);
		assert!(
			scores
				.values
				.iter()
				.all(|score| score.fract() == 0.0 && (3.0..=9.0).contains(score))
		);
	}

	let normalized = WineQualityWhite::decode(&WineQualityWhiteConfig::default())?;
	assert_eq!(normalized.matrix("labels")?.values[0], 6.0);
	let features = &normalized.matrix("features")?.values;
	assert!(features.iter().all(|value| (0.0..=1.0).contains(value)));
	for column in 0..11 {
		let values = features.iter().skip(column).step_by(11);
		assert!(values.clone().any(|&value| value == 0.0));
		assert!(values.clone().any(|&value| value == 1.0));
	}
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan device and network or cached Wine Quality packs"]
fn wine_quality_loads_and_collates() -> oa::Result<()> {
	let runtime = oa::Runtime::new()?;
	let red = WineQualityRed::load_on(&runtime, &WineQualityRedConfig::default())?;
	let white = WineQualityWhite::load_on(&runtime, &WineQualityWhiteConfig::default())?;
	assert_eq!(red.features().shape(), &[1_599, 11]);
	assert_eq!(white.features().shape(), &[4_898, 11]);
	let batch = collate(&[red.get_sample(0)?, white.get_sample(0)?])?;
	assert_eq!(batch.x.shape(), &[2, 11]);
	assert_eq!(batch.y.expect("quality scores").read::<f32>()?, [5.0, 6.0]);
	Ok(())
}
