//! Device-side esc50 contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached esc50 pack"]
fn esc50_decodes_clips_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::Esc50::load_on(&engine, &oads::Esc50Config::default())?;
	assert_eq!(dataset.len(), 2000);
	assert_eq!(dataset.classes().len(), 50);
	assert_eq!(dataset.classes()[0], "dog");
	assert_eq!(dataset.labels().shape(), &[2000]);
	assert_eq!(dataset.folds().shape(), &[2000]);
	assert_eq!(dataset.esc10().shape(), &[2000]);
	assert_eq!(dataset.lengths().shape(), &[2000]);

	// First lexically sorted clip is `1-100032-A-0`: fold 1,
	// class 0 (dog), ESC-10 member.
	assert_eq!(dataset.clip_id(0)?, "1-100032-A-0");
	assert_eq!(dataset.labels().read_f32()?[0], 0.0);
	assert_eq!(dataset.folds().read_f32()?[0], 1.0);
	assert_eq!(dataset.esc10().read_f32()?[0], 1.0);

	// Folds are balanced 400/400/400/400/400 and ESC-10 has 400 clips.
	let folds = dataset.folds().read_f32()?;
	for fold in 1..=5u8 {
		assert_eq!(
			folds.iter().filter(|value| **value == fold as f32).count(),
			400
		);
	}
	assert_eq!(
		dataset
			.esc10()
			.read_f32()?
			.iter()
			.filter(|value| **value == 1.0)
			.count(),
		400
	);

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
