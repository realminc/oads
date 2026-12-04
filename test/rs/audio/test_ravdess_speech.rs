//! Device-side ravdess_speech contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached ravdess_speech pack"]
fn ravdess_speech_decodes_clips_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::RavdessSpeech::load_on(&engine, &oads::RavdessSpeechConfig::default())?;
	assert_eq!(dataset.len(), 1440);
	assert_eq!(oads::audio::ravdess_speech::EMOTIONS.len(), 8);
	assert_eq!(dataset.labels().shape(), &[1440]);
	assert_eq!(dataset.actors().shape(), &[1440]);
	assert_eq!(dataset.lengths().shape(), &[1440]);

	// First zip member: Actor_01/03-01-01-01-01-01-01.wav -> neutral
	// (label 0), intensity 1, statement 1, repetition 1, actor 1.
	assert_eq!(dataset.clip_id(0)?, "03-01-01-01-01-01-01");
	assert_eq!(dataset.labels().read_f32()?[0], 0.0);
	assert_eq!(dataset.intensities().read_f32()?[0], 1.0);
	assert_eq!(dataset.statements().read_f32()?[0], 1.0);
	assert_eq!(dataset.repetitions().read_f32()?[0], 1.0);
	assert_eq!(dataset.actors().read_f32()?[0], 1.0);

	// Emotion counts: neutral 96, the other seven 192 each.
	let labels = dataset.labels().read_f32()?;
	for (emotion, expected) in [(0.0_f32, 96_usize), (1.0, 192), (7.0, 192)] {
		assert_eq!(
			labels.iter().filter(|value| **value == emotion).count(),
			expected
		);
	}
	let actors = dataset.actors().read_f32()?;
	assert_eq!(actors.iter().filter(|v| **v == 1.0).count(), 60);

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
