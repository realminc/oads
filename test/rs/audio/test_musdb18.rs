//! Device-side musdb18 contract. Requires a Vulkan device; the
//! pack is fetched once into `OA_DATA_DIR` (or `~/.oads`) and reused.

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
#[ignore = "requires a Vulkan device and network or cached musdb18 pack"]
fn musdb18_decodes_stems_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Musdb18::load_on(&engine, &oads::Musdb18Config::default())?;
	assert_eq!(dataset.len(), 150);
	assert_eq!(dataset.splits().shape()[0], 150);
	assert_eq!(dataset.lengths().shape()[0], 150);

	// Official partition: 100 train + 50 test.
	let splits = dataset.splits().read_f32()?;
	assert_eq!(splits.iter().filter(|split| **split == 0.0).count(), 100);
	assert_eq!(splits.iter().filter(|split| **split == 1.0).count(), 50);

	// First track: mixture decodes stereo to the recorded length.
	let mixture = dataset.get_item(0)?;
	assert_eq!(mixture.shape()[0], 2);
	assert_eq!(
		mixture.shape()[1],
		dataset.lengths().read_f32()?[0] as usize
	);

	// Separated stems align with the mixture.
	let vocals = dataset.stem(0, "vocals")?;
	assert_eq!(vocals.shape(), mixture.shape());
	assert!(dataset.stem(0, "guitar").is_err());
	let sample = dataset.get_sample(0)?;
	assert!(sample.y.is_some());
	Ok(())
}
