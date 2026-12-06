//! Device-side librispeech_train contract. Requires a Vulkan device;
//! the pack is fetched once into `OA_DATA_DIR` (or `~/.oads`) and reused.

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
#[ignore = "requires a Vulkan device and network or cached librispeech_train pack"]
fn librispeech_train_decodes_clips_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::LibrispeechTrain::load_on(&engine, &oads::LibrispeechTrainConfig::default())?;
	assert_eq!(dataset.len(), 104_014);
	assert_eq!(dataset.speakers().len(), 921);
	assert_eq!(dataset.speaker_ids().shape(), &[104_014]);
	assert_eq!(dataset.lengths().shape(), &[104_014]);
	assert_eq!(dataset.transcripts().shape()[0], 104_014);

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
