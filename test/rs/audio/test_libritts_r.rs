//! Device-side libritts_r contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached libritts_r pack"]
fn libritts_r_decodes_dev_clean() -> oa::Result<()> {
	let engine = engine()?;
	let config = oads::LibrittsRConfig {
		split: oads::LibrittsRSplit::Dev,
		..Default::default()
	};
	let dataset = oads::LibrittsR::load_on(&engine, &config)?;
	assert_eq!(dataset.len(), 5_736);
	assert_eq!(dataset.speaker_ids().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.transcripts().shape()[0], dataset.len() as usize);

	let (file, split, speaker) = dataset.clip_id(0)?;
	assert_eq!(split, "dev-clean");
	let _ = (file, speaker);

	let waveform = dataset.get_item(0)?;
	assert_eq!(waveform.shape()[0], 1);
	assert_eq!(
		waveform.shape()[1],
		dataset.lengths().read_f32()?[0] as usize
	);
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan device and network or cached libritts_r pack"]
fn libritts_r_decodes_train_clean_100() -> oa::Result<()> {
	let engine = engine()?;
	let config = oads::LibrittsRConfig {
		split: oads::LibrittsRSplit::Train,
		..Default::default()
	};
	let dataset = oads::LibrittsR::load_on(&engine, &config)?;
	assert_eq!(dataset.len(), 33_232);
	Ok(())
}
