//! Device-side colorectal_histology dataset contract. Requires a
//! Vulkan device; the pack is fetched once into `OA_DATA_DIR` (or
//! `~/.oads`) and reused.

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
#[ignore = "requires a Vulkan device and network or cached colorectal_histology pack"]
fn colorectal_histology_indexes_and_decodes_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::ColorectalHistology::load_on(
		&engine,
		&oads::ColorectalHistologyConfig {
			size: Some((64, 64)),
			..Default::default()
		},
	)?;
	assert_eq!(dataset.len(), 5_000);
	assert_eq!(dataset.classes().len(), 8);
	assert_eq!(dataset.classes()[0], "01_TUMOR");
	let labels = dataset.labels().read::<f32>()?;
	for class in 0..8 {
		assert_eq!(labels.iter().filter(|v| **v == class as f32).count(), 625);
	}

	let item = dataset.get_item(0)?;
	assert_eq!(item.shape(), &[3, 64, 64]);
	Ok(())
}
