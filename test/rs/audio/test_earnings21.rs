//! Device-side earnings21 contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached earnings21 pack"]
fn earnings21_decodes_corpus() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Earnings21::load_on(&engine, &oads::Earnings21Config::default())?;
	assert_eq!(dataset.len(), 44);
	assert_eq!(dataset.sectors().len(), 9);
	assert_eq!(dataset.labels().shape()[0], 44);
	assert_eq!(dataset.durations().shape()[0], 44);
	assert_eq!(dataset.sample_rates().shape()[0], 44);
	assert_eq!(dataset.transcripts().shape()[0], 44);

	let rates = dataset.sample_rates().read_f32()?;
	assert!(rates.iter().all(|rate| *rate >= 8_000.0));
	assert!(rates.contains(&24_000.0));
	let eval = dataset.eval().read_f32()?;
	assert_eq!(eval.iter().filter(|flag| **flag == 1.0).count(), 11);
	let durations = dataset.durations().read_f32()?;
	assert!(durations.iter().all(|d| *d > 1_000.0));

	// First sorted stem is 4320211 (Monro Inc, 24 kHz, eval member).
	assert_eq!(dataset.clip_id(0)?, "4320211");
	assert_eq!(rates[0], 24_000.0);
	assert_eq!(eval[0], 1.0);

	let tokens = dataset.tokens(0)?;
	assert!(tokens.len() > 5_000);
	assert_eq!(tokens[0].text, "Good");
	assert_eq!(tokens[0].speaker, 0);
	assert!(tokens[1].text.starts_with("morning"));

	let waveform = dataset.get_item(0)?;
	assert_eq!(waveform.shape()[0], 1);
	let sample = dataset.get_sample(0)?;
	assert!(sample.y.is_some());
	Ok(())
}
