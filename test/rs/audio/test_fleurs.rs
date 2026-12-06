//! Device-side fleurs contract. Requires a Vulkan device; the pack
//! is fetched once into `OA_DATA_DIR` (or `~/.oads`) and reused.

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
#[ignore = "requires a Vulkan device and network or cached fleurs pack"]
fn fleurs_decodes_train_split() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Fleurs::load_on(&engine, &oads::FleursConfig::default())?;
	assert!(dataset.len() > 2_000);
	assert_eq!(dataset.speaker_ids().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.genders().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.transcripts().shape()[0], dataset.len() as usize);

	let waveform = dataset.get_item(0)?;
	assert_eq!(waveform.shape()[0], 1);
	assert_eq!(
		waveform.shape()[1],
		dataset.lengths().read_f32()?[0] as usize
	);
	let sample = dataset.get_sample(0)?;
	assert!(sample.y.is_some());
	Ok(())
}
