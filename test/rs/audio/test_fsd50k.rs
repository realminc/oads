//! Device-side fsd50k contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached fsd50k pack"]
fn fsd50k_decodes_clips_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Fsd50k::load_on(&engine, &oads::Fsd50kConfig::default())?;
	assert_eq!(dataset.len(), 51_197);
	assert_eq!(dataset.splits().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.licenses().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.lengths().shape()[0], dataset.len() as usize);

	// Upstream partition: 36,796 train + 4,170 val + 10,231 eval.
	let splits = dataset.splits().read_f32()?;
	assert_eq!(splits.iter().filter(|split| **split == 0.0).count(), 36_796);
	assert_eq!(splits.iter().filter(|split| **split == 1.0).count(), 4_170);
	assert_eq!(splits.iter().filter(|split| **split == 2.0).count(), 10_231);

	// License vocabulary is the four upstream CC families.
	let names = dataset.license_names();
	assert!(names.iter().any(|name| name == "CC0-1.0"));
	assert!(names.iter().any(|name| name == "CC-BY-3.0"));

	// First clip decodes to the recorded length and carries tags.
	let waveform = dataset.get_item(0)?;
	assert!(waveform.shape()[0] >= 1);
	assert_eq!(
		waveform.shape()[1],
		dataset.lengths().read_f32()?[0] as usize
	);
	assert!(!dataset.tags(0)?.is_empty());
	let sample = dataset.get_sample(0)?;
	assert!(sample.y.is_some());
	Ok(())
}
