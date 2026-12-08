//! Device-side tau_urban contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached tau_urban pack"]
fn tau_urban_decodes_clips_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::TauUrban::load_on(&engine, &oads::TauUrbanConfig::default())?;
	assert_eq!(dataset.len(), 23_035);
	assert_eq!(dataset.scenes().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.devices().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.lengths().shape()[0], dataset.len() as usize);

	// Ten scene classes and nine device ids.
	assert_eq!(dataset.scene_names().len(), 10);
	assert_eq!(dataset.device_names().len(), 9);

	// First clip decodes mono to the recorded length (10 s @ 44.1 kHz).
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
