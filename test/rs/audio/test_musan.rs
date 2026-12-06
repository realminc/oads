//! Device-side musan contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached musan pack"]
fn musan_decodes_clips_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Musan::load_on(&engine, &oads::MusanConfig::default())?;
	assert!(dataset.len() > 1_900);
	assert_eq!(dataset.kinds().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.sources().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.lengths().shape()[0], dataset.len() as usize);

	// All three partitions are populated; kind 1 (noise) dominates.
	let kinds = dataset.kinds().read_f32()?;
	for kind in 0..3u8 {
		assert!(kinds.contains(&(kind as f32)));
	}
	assert!(dataset.source_names().len() >= 4);

	// First row decodes to the recorded length at 16 kHz mono.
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
