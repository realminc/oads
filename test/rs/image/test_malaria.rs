//! Device-side malaria dataset contract. Requires a Vulkan device;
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
#[ignore = "requires a Vulkan device and network or cached malaria pack"]
fn malaria_indexes_and_decodes_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Malaria::load_on(
		&engine,
		&oads::MalariaConfig {
			size: Some((64, 64)),
			..Default::default()
		},
	)?;
	assert_eq!(dataset.len(), 27_558);
	assert_eq!(dataset.classes(), &["Parasitized", "Uninfected"]);
	let labels = dataset.labels().read::<f32>()?;
	assert_eq!(labels.iter().filter(|v| **v == 0.0).count(), 13_779);
	assert_eq!(labels.iter().filter(|v| **v == 1.0).count(), 13_779);

	let item = dataset.get_item(0)?;
	assert_eq!(item.shape(), &[3, 64, 64]);
	let batch = oa::data::collate(&[dataset.get_sample(27_557)?])?;
	assert_eq!(batch.x.shape(), &[1, 3, 64, 64]);
	Ok(())
}
