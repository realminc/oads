//! Device-side demand contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached demand pack"]
fn demand_decodes_channels_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Demand::load_on(&engine, &oads::DemandConfig::default())?;
	// 18 environments x up-to-16 channels x both rates.
	assert!(dataset.len() > 500);
	assert_eq!(dataset.environments().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.channels().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.sample_rates().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.lengths().shape()[0], dataset.len() as usize);

	// All environments populated; both rates present.
	assert_eq!(dataset.env_names().len(), 18);
	let rates = dataset.sample_rates().read_f32()?;
	assert!(rates.contains(&16000.0) && rates.contains(&48000.0));
	let channels = dataset.channels().read_f32()?;
	assert!(
		channels
			.iter()
			.all(|channel| *channel >= 1.0 && *channel <= 16.0)
	);

	// First row decodes to the recorded length as mono.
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
