//! Device-side Palmer Penguins dataset contract. Requires a Vulkan device;
//! the pack is fetched once into `OA_DATA_DIR` (or `~/.oads`) and reused.

use oa::data::Dataset;

fn engine() -> oa::Result<oa::Runtime> {
	let selection = match std::env::var("OA_TEST_DEVICE_INDEX") {
		Ok(index) => oa::DeviceSelection::Index(
			index
				.parse()
				.expect("OA_TEST_DEVICE_INDEX must be a nonnegative integer"),
		),
		Err(std::env::VarError::NotPresent) => oa::DeviceSelection::Automatic,
		Err(_) => panic!("OA_TEST_DEVICE_INDEX must be Unicode"),
	};
	let engine = oa::Runtime::builder().devices(selection).build()?;
	oa::Runtime::set_default(engine.clone());
	Ok(engine)
}

#[test]
#[ignore = "requires a Vulkan device and network or cached penguins pack"]
fn penguins_loads_and_collates() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Penguins::load_on(&engine, &oads::PenguinsConfig::default())?;
	assert_eq!(dataset.len(), 334);
	assert_eq!(dataset.features().shape(), &[334, 4]);
	assert_eq!(dataset.labels().shape(), &[334]);

	// Species counts are Adelie 146 / Chinstrap 68 / Gentoo 120 and the
	// processed features are already min-max normalized to [0, 1].
	let labels = dataset.labels().read::<f32>()?;
	assert_eq!(
		[
			labels.iter().filter(|v| **v == 0.0).count(),
			labels.iter().filter(|v| **v == 1.0).count(),
			labels.iter().filter(|v| **v == 2.0).count(),
		],
		[146, 68, 120]
	);
	let features = dataset.features().read::<f32>()?;
	assert!(features.iter().all(|v| (0.0..=1.0).contains(v)));

	// Canonical first row: Adelie with culmen 0.2545/0.6667, flipper 0.1525,
	// body mass 0.2917 in normalized units.
	assert_eq!(labels[0], 0.0);
	for (value, expected) in features[..4]
		.iter()
		.zip([0.25454545, 0.6666667, 0.15254237, 0.29166667])
	{
		assert!((value - expected).abs() < 1e-6, "{value} != {expected}");
	}
	assert_eq!(oads::tabular::SPECIES[0], "Adelie");

	let batch = oa::data::collate(&[dataset.get_sample(0)?, dataset.get_sample(1)?])?;
	assert_eq!(batch.x.shape(), &[2, 4]);
	Ok(())
}
