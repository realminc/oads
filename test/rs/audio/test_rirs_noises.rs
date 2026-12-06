//! Device-side rirs_noises contract. Requires a Vulkan device; the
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
#[ignore = "requires a Vulkan device and network or cached rirs_noises pack"]
fn rirs_noises_decodes_members_lazily() -> oa::Result<()> {
	let engine = engine()?;
	let dataset = oads::RirsNoises::load_on(&engine, &oads::RirsNoisesConfig::default())?;
	assert!(dataset.len() > 60_000);
	assert_eq!(dataset.kinds().shape()[0], dataset.len() as usize);
	assert_eq!(dataset.lengths().shape()[0], dataset.len() as usize);

	// The three collections all appear in the kind membership.
	assert!(dataset.kind_names().len() >= 3);
	let kinds = dataset.kinds().read_f32()?;
	for kind in 0..dataset.kind_names().len() {
		assert!(kinds.contains(&(kind as f32)));
	}

	// RIRs are short impulse responses, well under a minute.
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
