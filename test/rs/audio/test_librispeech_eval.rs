//! Device-side librispeech_eval contract. Requires a Vulkan device;
//! the pack is fetched once into `OA_DATA_DIR` (or `~/.oads`) and
//! reused.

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
#[ignore = "requires a Vulkan device and network or cached librispeech_eval pack"]
fn librispeech_eval_decodes_test_clean() -> oa::Result<()> {
	let engine = engine()?;
	let config = oads::LibrispeechEvalConfig {
		split: oads::LibrispeechEvalSplit::TestClean,
		..Default::default()
	};
	let dataset = oads::LibrispeechEval::load_on(&engine, &config)?;
	assert_eq!(dataset.len(), 2_620);
	assert_eq!(dataset.speaker_ids().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.lengths().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.transcripts().shape()[0], dataset.len() as usize);

	// First sorted clip is utterance 6930-75918-0000 from speaker 1089.
	let (file, split, speaker) = dataset.clip_id(0)?;
	assert_eq!(file, "6930-75918-0000");
	assert_eq!(split, "test-clean");
	assert_eq!(speaker, "6930");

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

#[test]
#[ignore = "requires a Vulkan device and network or cached librispeech_eval pack"]
fn librispeech_eval_decodes_dev_other() -> oa::Result<()> {
	let engine = engine()?;
	let config = oads::LibrispeechEvalConfig {
		split: oads::LibrispeechEvalSplit::DevOther,
		..Default::default()
	};
	let dataset = oads::LibrispeechEval::load_on(&engine, &config)?;
	assert_eq!(dataset.len(), 2_864);
	Ok(())
}
