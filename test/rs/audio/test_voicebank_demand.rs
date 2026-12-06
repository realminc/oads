//! Device-side voicebank_demand contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached voicebank_demand pack"]
fn voicebank_demand_pairs_noisy_with_aligned_clean() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::VoicebankDemand::load_on(&engine, &oads::VoicebankDemandConfig::default())?;
	assert_eq!(dataset.len(), 12_396);
	assert_eq!(dataset.speaker_names().len(), 30);
	assert_eq!(dataset.splits().shape(), &[12_396]);
	assert_eq!(dataset.speakers().shape(), &[12_396]);
	assert_eq!(dataset.lengths().shape(), &[12_396]);

	// Upstream membership: 11,572 train, 824 test.
	let splits = dataset.splits().read_f32()?;
	assert_eq!(splits.iter().filter(|value| **value == 0.0).count(), 11_572);
	assert_eq!(splits.iter().filter(|value| **value == 1.0).count(), 824);

	// Train and test speakers are disjoint by construction.
	let speakers = dataset.speakers().read_f32()?;
	let mut train_speakers: Vec<i64> = speakers
		.iter()
		.zip(splits.iter())
		.filter(|(_, split)| **split == 0.0)
		.map(|(speaker, _)| *speaker as i64)
		.collect();
	train_speakers.sort_unstable();
	train_speakers.dedup();
	let mut test_speakers: Vec<i64> = speakers
		.iter()
		.zip(splits.iter())
		.filter(|(_, split)| **split == 1.0)
		.map(|(speaker, _)| *speaker as i64)
		.collect();
	test_speakers.sort_unstable();
	test_speakers.dedup();
	assert_eq!(train_speakers.len(), 28);
	assert_eq!(test_speakers.len(), 2);
	assert!(
		train_speakers
			.iter()
			.all(|speaker| !test_speakers.contains(speaker))
	);

	let noisy = dataset.get_item(0)?;
	assert_eq!(noisy.shape()[0], 1);
	assert_eq!(noisy.shape()[1], dataset.lengths().read_f32()?[0] as usize);
	let sample = dataset.get_sample(0)?;
	let clean = sample.y.expect("paired sample carries a clean label");
	assert_eq!(clean.shape(), noisy.shape());
	Ok(())
}
