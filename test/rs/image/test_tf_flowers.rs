//! Device-side tf_flowers dataset contract. Requires a Vulkan device;
//! the pack is fetched once into `OA_DATA_DIR` (or `~/.oads`) and
//! reused.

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
#[ignore = "requires a Vulkan device and network or cached tf_flowers pack"]
fn tf_flowers_indexes_and_decodes_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::TfFlowers::load_on(
		&engine,
		&oads::TfFlowersConfig {
			size: Some((224, 224)),
			..Default::default()
		},
	)?;
	assert_eq!(dataset.len(), 3_670);
	assert_eq!(
		dataset.classes(),
		&["daisy", "dandelion", "roses", "sunflowers", "tulips"]
	);
	assert_eq!(dataset.labels().shape(), &[3_670]);

	let labels = dataset.labels().read::<f32>()?;
	for (class, count) in [633_usize, 898, 641, 699, 799].iter().enumerate() {
		assert_eq!(
			labels.iter().filter(|v| **v == class as f32).count(),
			*count
		);
	}

	let item = dataset.get_item(0)?;
	assert_eq!(item.shape(), &[3, 224, 224]);
	let batch = oa::data::collate(&[dataset.get_sample(3_669)?])?;
	assert_eq!(batch.x.shape(), &[1, 3, 224, 224]);
	Ok(())
}
