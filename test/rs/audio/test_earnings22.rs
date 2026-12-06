//! Device-side earnings22 contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached earnings22 pack"]
fn earnings22_decodes_corpus() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Earnings22::load_on(&engine, &oads::Earnings22Config::default())?;
	assert_eq!(dataset.len(), 125);
	assert_eq!(dataset.dialects().len(), 4);
	assert_eq!(dataset.countries().len(), 27);
	assert_eq!(dataset.labels().shape()[0], 125);
	assert_eq!(dataset.country_ids().shape()[0], 125);
	assert_eq!(dataset.durations().shape()[0], 125);
	assert_eq!(dataset.sample_rates().shape()[0], 125);
	assert_eq!(dataset.channels().shape()[0], 125);
	assert_eq!(dataset.transcripts().shape()[0], 125);

	let rates = dataset.sample_rates().read_f32()?;
	assert!(rates.iter().all(|rate| *rate >= 8_000.0));
	let channels = dataset.channels().read_f32()?;
	assert_eq!(channels.iter().filter(|c| **c == 2.0).count(), 44);
	let eval = dataset.eval().read_f32()?;
	assert_eq!(eval.iter().filter(|flag| **flag == 1.0).count(), 10);
	let durations = dataset.durations().read_f32()?;
	assert!(durations.iter().all(|d| *d > 500.0));

	// Row 0 is 4468679 (PAM, Argentina): "Other" dialect, 16 kHz
	// joint stereo, not an eval member.
	assert_eq!(dataset.clip_id(0)?, "4468679");
	assert_eq!(rates[0], 16_000.0);
	assert_eq!(channels[0], 2.0);
	assert_eq!(eval[0], 0.0);

	let tokens = dataset.tokens(0)?;
	assert!(tokens.len() > 5_000);
	assert_eq!(tokens[0].text, "Good");
	assert_eq!(tokens[0].speaker, 0);
	assert_eq!(tokens[1].text, "morning");

	let waveform = dataset.get_item(0)?;
	assert_eq!(waveform.shape()[0], 2);
	let sample = dataset.get_sample(0)?;
	assert!(sample.y.is_some());
	Ok(())
}
