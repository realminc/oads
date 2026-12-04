//! Device-side BCCD detection contract. Requires a Vulkan device;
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
#[ignore = "requires a Vulkan device and network or cached bccd pack"]
fn bccd_indexes_official_splits() -> oa::Result<()> {
	let engine = engine()?;
	let train = oads::Bccd::load_on(&engine, &oads::BccdConfig::default())?;
	assert_eq!(train.len(), 205);
	assert_eq!(train.classes(), &["Platelets", "RBC", "WBC"]);
	let boxes = train.boxes().read::<f32>()?;
	assert_eq!(train.boxes().shape()[1], 5);
	assert_eq!(boxes.len() / 5, 2_805);
	assert!(
		boxes
			.as_chunks::<5>()
			.0
			.iter()
			.all(|row| { row[2] >= row[0] && row[3] >= row[1] && (0.0..=2.0).contains(&row[4]) })
	);
	// First train image BloodImage_00001 carries 1 WBC + 18 RBC = 19 boxes.
	let first = train.boxes_at(0)?.read::<f32>()?;
	assert_eq!(first.len() / 5, 19);
	assert_eq!(first[4], 2.0); // first object is WBC
	assert!(
		first[5..]
			.as_chunks::<5>()
			.0
			.iter()
			.all(|row| row[4] == 1.0)
	);

	let test = oads::Bccd::load_on(
		&engine,
		&oads::BccdConfig {
			split: oads::BccdSplit::Test,
			..oads::BccdConfig::default()
		},
	)?;
	assert_eq!(test.len(), 72);

	let image = train.get_item(0)?;
	assert_eq!(image.shape().len(), 3);
	assert_eq!(image.shape()[0], 3);
	Ok(())
}
